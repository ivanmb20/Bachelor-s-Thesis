# Funciones de `3d_rheometer.ipynb`: qué hace cada una y por qué está construida así

Este documento recorre, celda por celda, la sección **Funciones** del notebook
`3d_rheometer/Claude/3d_rheometer.ipynb` (versión `claude-v8`, ver `CHANGELOG.md`; C13 solo agrega gráficas, descritas en el CHANGELOG). Para cada función se explica:

- **Qué hace**: entradas, salidas y en qué parte de la simulación se usa.
- **Cómo se construye**: la física o la geometría de la que sale cada línea.
- **Detalles y advertencias**: decisiones de implementación, correcciones (C1–C10) y puntos a vigilar.

El documento se actualiza con cada versión nueva del notebook. Cuando una función cambia, su apartado se
reescribe y el cambio queda anotado en `CHANGELOG.md`.

---

## 0. Contexto: notación y parámetros que usan las funciones

| Código | Tesis | Valor (v6) | Significado |
| --- | --- | --- | --- |
| `GEOMETRY_MODE` | — | `"celda_gap"` | Dominio simulado: celda periódica del gap o reómetro `"completo"` (C12) |
| `DELTA` | $\delta = R_o/R_i$ | 1.0844 (Z3-DIN) | Relación de radios (ISO 3219: $\delta \le 1.2$); en v5, 1.1758 |
| `GAP_PARTICLES` | — | 10 | Separaciones $r_0$ a lo ancho del gap |
| `SECTOR_ARC`, `SECTOR_ANGLE` | $\Delta\theta$ | $20\,r_0$ en $R_i$; 9.67° | Ancho de la celda periódica en $\theta$ |
| `PERIODIC_Z_LAYERS`, `HZ` | $H_z$ | 16 capas; $16\,dz$ | Altura de la celda periódica en $z$ |
| `R_in` | $R_i$ | $10\,r_0/(\delta-1)$ = 5.924 cm | Radio del rotor (Z3-DIN escalado 4.74 veces); en v4, 0.60 cm |
| `R_out` | $R_o$ | $\delta R_i$ = 6.424 cm | Radio de la copa; en v4, 0.7055 cm |
| `kappa` | $\kappa = R_i/R_o$ | 0.9222 | Cociente de radios |
| `omega` | $\Omega$ | 0 (en reposo) | Velocidad angular del rotor |
| `G`, `H`, `p`, `q` | $G, H, p, q$ | 0.3, 0.00075, 3, 5 | Constantes de la ley de Greenspan |
| `r_0` | $r_0$ | 0.05 cm | Distancia de equilibrio de un par |
| `r_c` | $r_c$ | $1.36\,r_0$ = 0.068 cm | Radio de corte de la interacción |
| `rMin` | — | $0.25\,r_0$ | Distancia mínima efectiva (evita fuerzas infinitas) |
| `r_skin` | — | $0.5\,r_0$ | Espesor de la piel de la lista de Verlet |
| `dx`, `d` | — | $r_0$ | Separación horizontal de la red inicial |
| `dz` | — | $1.3\,r_0$ | Separación entre capas de la red inicial |
| `h` | $h$ | $10^{-4}$ s | Paso de tiempo |
| `damp`, `damp_t` | — | 0.75, 0.75 | Restitución normal y tangencial en las paredes |
| `alpha` | $\alpha$ | 60° | Semiángulo del cono del rotor (120° de apertura) |

**Geometría** (calculada en `derive_parameters()`, C11). Los radios ya no se fijan a mano: se fijan la relación
$\delta$ y el número de partículas en el gap, y $R_i = $ `GAP_PARTICLES`$\,r_0/(\delta-1)$. Todas las longitudes son
múltiplos de $R_i$ con las proporciones de ISO 3219 (anexo A): $L = 3R_i$, $L' = R_i$ (del borde inferior del cilindro
al fondo de la copa), capa sobre la tapa $L'' = R_i$ y cono de 120°. Con $R_i = 2.844$ cm: el fondo de la copa está en
$z_b = 0$; la punta del cono en $z_f = z_0 - R_i\cot\alpha \approx 1.202$ cm; la base del cono (inicio del cilindro) en
$z_0 = 2.844$ cm; la tapa del rotor en $z_{top} = z_0 + L = 11.374$ cm; y la superficie de la capa de partículas en
$z_{par} = 14.218$ cm. La celda 7 comprueba las condiciones de la norma ($\delta \le 1.2$, $L/R_i \ge 3$,
$L'/R_i \ge 1$, $90° \le$ ángulo del cono $\le 150°$) y detiene el notebook si alguna falla. El eje del rotor
($r_s = 0.3\,r_i$ en la geometría estándar) no se modela: sobre la tapa el fluido ocupa todo el disco.

**Por qué el número de partículas crece tanto.** En unidades de $r_0$ todo el problema depende solo de $\delta$ y de
`GAP_PARTICLES`: $R_i/r_0 = $ `GAP_PARTICLES`$/(\delta - 1)$ y el volumen de fluido es proporcional a $R_i^3$, así que

$$N \approx \rho^*\,\frac{V}{R_i^3}\left(\frac{\texttt{GAP\_PARTICLES}}{\delta - 1}\right)^3 .$$

Pasar de 2.11 a 10 partículas en el gap multiplica $N$ por $(10/2.11)^3 \approx 106$: de 16 203 a **1 661 719**
partículas (219 capas). Con la geometría estándar ($\delta = 1.0847$) serían unos 11 millones; con $\delta = 1.2$, el
límite de la norma, unos 1.3 millones. Solo ~30 % de las partículas están en el gap del cilindro; el resto está bajo
el rotor y sobre la tapa.

### Celda periódica del gap (C12, `GEOMETRY_MODE = "celda_gap"`)

**Por qué.** Con el reómetro completo y 10 partículas en el gap del Z3-DIN harían falta unos 11 millones de
partículas (ver `PROPUESTA_CELDA_PERIODICA.md`). El flujo de Couette laminar, $\vec v = v_\theta(r)\,\hat e_\theta$, no
depende de $\theta$ ni de $z$, así que se simula un trozo del gap cilíndrico: arco de `SECTOR_ARC` $= 20\,r_0$ medido
en $R_i$ ($\Delta\theta = 9.67°$), altura $H_z = 16\,dz$ y el gap completo de $10\,r_0$. Son **3 296 partículas**.

**Fronteras periódicas.**
- **En $\theta$:** la imagen de una partícula es la misma partícula **girada** $\pm\Delta\theta$ alrededor del eje $z$
  (posición y velocidad giradas). No es una traslación: es la simetría del problema. Conserva $L_z$.
- **En $z$:** traslación de $\pm H_z$, como en las condiciones periódicas usuales.

**Qué cambia en cada función.**

| Función | Cambio |
| --- | --- |
| `derive_parameters` | Calcula `SECTOR_ANGLE`, `HZ`, `TORQUE_SCALE` $= 2\pi/\Delta\theta$ y los argumentos `KERNEL_ANGLE`, `KERNEL_HZ` de los kernels (0 en modo completo). En la celda: $L = H_z$, sin fondo ni tapa. `L_ISO`, `LB_ISO` guardan el reómetro representado para la comprobación ISO |
| `rotor_depth` | En la celda el rotor es un cilindro sin extremos: profundidades del cono y de la tapa infinitas |
| `gen_pp_3d` | Vectorizada (misma red y mismo orden). Conserva solo $0 \le \theta < \Delta\theta$ y quita, con `remove_seam_overlaps`, una partícula de cada par a menos de $0.8\,r_0$ a través de la cara en $\theta$ (la red cartesiana no coincide consigo misma al girarla; se quitan unas 32) |
| `build_verlet_list_mod_numba` | Crea imágenes de las partículas a menos de $r_l$ de una cara, para encontrar los pares que se tocan a través de ella. Guarda el índice real $j$ |
| `_min_image_d` (nueva) | Para cada par elige la imagen de $j$ más cercana a $i$: giro $k \in \{0, \pm1\}$ y traslación en $z$. Como se elige en cada paso, la lista sigue valiendo aunque una partícula cruce una cara |
| `_compute_net_forces_numba` | Usa `_min_image_d`. La fuerza sobre la imagen se gira $-k\Delta\theta$ antes de restarla a $j$ (tercera ley de Newton en el marco de $j$) |
| `_greenspan_force_d` (nueva) | El cálculo de la fuerza a partir de $\vec d = \vec r_i - \vec r_j$; `_lj_force_scalar_numba` ahora la llama |
| `min_image_vectors`, `pair_displacements` (nuevas) | Versión vectorizada de la imagen mínima; las usan la energía, el diagnóstico, el vecino más cercano y $g(r)$ |
| `should_rebuild_list` | Mide el desplazamiento con imagen mínima: cruzar una cara no cuenta como movimiento |
| `apply_periodic` (nueva) | Al inicio de `keepInside`: gira $\mp\Delta\theta$ las partículas que salieron por una cara en $\theta$ y aplica el módulo $H_z$ en $z$. Se desactiva la reflexión en fondo y tapa |
| `unwrap_frames` (nueva) | Reconstruye trayectorias continuas para el MSD (E1), deshaciendo los giros y traslaciones |
| Termostato, torca | Bins radiales solo en el gap; la torca del sector se multiplica por $2\pi/\Delta\theta$ (anillo completo de altura $H_z$) |

**Validez.** Arco y $H_z$ $\ge 2(r_c + r_{skin})$ (lo comprueba `derive_parameters`). La prueba T0b verifica que la lista
periódica es idéntica a una búsqueda de fuerza bruta con imágenes y que $\vec F = -\nabla U$ en partículas junto a
las caras. Con `GEOMETRY_MODE = "completo"` todo se reduce exactamente a la versión anterior.

### Paredes de Greenspan con capa de Langevin (C14, `WALL_MODEL = "greenspan_langevin"`)

**Por qué.** Con paredes que solo reflejan, un líquido cohesivo se despega de ellas (las paredes no lo atraen) y
desliza; además, la única forma de transmitir momento angular era el choque, y casi nadie chocaba.

**`wall_force_magnitude(d)`, `wall_forces(X)`.** La pared se modela como un plano de partículas de Greenspan con
densidad superficial $\sigma_w$ (`WALL_DENSITY` $/r_0^2$). Sumando la ley de fuerza sobre el plano, con el anillo de
radio $\rho$ a distancia $r = \sqrt{d^2+\rho^2}$ y área $2\pi\rho\,d\rho = 2\pi r\,dr$:

$$U_w(d) = 2\pi\sigma_w\int_d^{r_c}[U(r) - U(r_c)]\,r\,dr, \qquad f(d) = -\frac{dU_w}{dd} = 2\pi\sigma_w\,d\,[U(d) - U(r_c)].$$

Para $d < 0.83\,r_0$ es repulsiva y para $0.83\,r_0 < d < r_c$ atractiva: la pared "moja" como una capa más de fluido.
Es radial (no hace torca). Se suma en `compute_net_forces_verlet_mod_numba` y en `accelerations`. Como
$R_i \approx 118\,r_0$, se usa la aproximación de pared plana.

**`apply_wall_langevin(X, V, omega_wall, mass, torque)`.** Se llama al final de `keepInside`. Para las partículas a
menos de `WALL_LAYER` $r_0$ de una pared aplica la solución exacta de Ornstein-Uhlenbeck en un paso:

$$\vec v \leftarrow \vec v_w + (\vec v - \vec v_w)\,e^{-\gamma h} + \sqrt{(1 - e^{-2\gamma h})\,k_BT_w/m}\;\vec\xi,$$

con $\vec v_w = \Omega\hat z\times\vec r$ en el rotor y $0$ en la copa, $\gamma = $ `WALL_GAMMA_T0` $/t_0$ y $\vec\xi$
gaussiana. En promedio el fluido junto a la pared se mueve con ella (no deslizamiento) y su temperatura tiende a
$T_w$: las paredes absorben el calor viscoso, como en un reómetro real. El cambio $m\,r\,\Delta v_\theta$ se suma a la
torca de la pared con `_add_torque`.

**Reflexión.** Con estas paredes, `keepInside` refleja de forma elástica (`damp` y `damp_t` iguales a 1) solo como
respaldo; el parámetro `ROT_DAMP_T` de E2 ya no interviene.

### Cómo se encadenan las funciones en un paso de tiempo

Todas las corridas (diagnóstico, pruebas, simulación larga) usan el mismo esquema Leap-Frog en su forma
*kick–drift–kick*:

$$
\vec v_i^{\,n+1/2} = \vec v_i^{\,n} + \frac{h}{2}\,\vec a_i^{\,n}, \qquad
\vec r_i^{\,n+1} = \vec r_i^{\,n} + h\,\vec v_i^{\,n+1/2}, \qquad
\vec v_i^{\,n+1} = \vec v_i^{\,n+1/2} + \frac{h}{2}\,\vec a_i^{\,n+1}.
$$

Es algebraicamente el mismo Leap-Frog de Greenspan (velocidades a medio paso), pero deja posición y velocidad en
el mismo instante $t_n$, que es lo que se necesita para calcular la energía y guardar frames.

```mermaid
flowchart TD
    A["gen_pp_3d: red inicial"] --> B["getInitialVelocities3D<br/>(+ apply_boundary_velocity_filter_3D)"]
    B --> C["build_verlet_list_mod_numba"]
    C --> D["compute_net_forces_verlet_mod_numba<br/>→ a⁰ = F/m"]
    D --> E["kick: v += h/2·a"]
    E --> F["drift: r += h·v"]
    F --> G["keepInside: reflexiones en fondo, tapa, copa y rotor"]
    G --> H{"should_rebuild_list?"}
    H -- sí --> I["build_verlet_list_mod_numba"]
    H -- no --> J["fuerzas → a"]
    I --> J
    J --> K["kick: v += h/2·a"]
    K --> E
```

### Mapa de celdas de la sección Funciones

| Celda | Contenido |
| --- | --- |
| 13 | `rotor_depth`: geometría del rotor |
| 14 | `gen_pp_3d`: red inicial de partículas |
| 15 | `build_verlet_list_mod_numba` (por celdas, $O(N)$) y `build_verlet_list_bruteforce_numba` ($O(N^2)$, referencia) |
| 16 | `build_verlet_list_mod`: lista de Verlet en Python (deprecada, ilustrativa) |
| 17 | Nota: convención $\vec r_{ij} = \vec r_i - \vec r_j$ y ley de Greenspan |
| 18 | `_lj_force_scalar_numba`: fuerza de un par (numba) |
| 19 | `lj_force_scalar`: fuerza de un par (Python, referencia) |
| 20 | `compute_net_forces_verlet_mod`: fuerza neta (Python, referencia) |
| 21 | Nota: fuerza neta, gravedad y energía (C2) |
| 22 | `_compute_net_forces_numba`: suma de fuerzas de pares (numba) |
| 23 | `compute_net_forces_verlet_mod_numba`, `accelerations`, `compute_total_energy`, `energy_state` |
| 24 | `should_rebuild_list`: criterio de reconstrucción de la lista |
| 25 | `apply_boundary_velocity_filter_3D`: velocidad inicial de las partículas pegadas al rotor |
| 26–27 | `keepInside` y `_add_torque`: condiciones de frontera y torca |
| 28 | `getInitialVelocities3D`: velocidades iniciales |
| 29–30 | Prueba T0: geometría del rotor y T0b: lista de Verlet por celdas |
| 31–32 | Prueba T1: ley de fuerza de Greenspan |
| 33–34 | `diagnose_force_state`, `run_force_diagnostic`: diagnóstico contra `dt` |
| 35–36 | Prueba de energía contra la separación entre capas `dz` |

Las funciones auxiliares de la celda 4 (`compute_equilibrium_radius`, `pair_potential_U`, `well_depth`) se
explican aquí también porque las usan casi todas las funciones de abajo.

---

## Celda 4 · Radio de equilibrio, potencial y profundidad del pozo

### `compute_equilibrium_radius(G, H, p, q)`

**Qué hace.** Devuelve $r_0$, la distancia a la que la fuerza entre dos partículas se anula.

**Construcción.** La magnitud de la fuerza de Greenspan es $F(r) = -G/r^p + H/r^q$. Igualándola a cero:

$$\frac{G}{r_0^{p}} = \frac{H}{r_0^{q}} \;\Rightarrow\; r_0^{\,q-p} = \frac{H}{G} \;\Rightarrow\; r_0 = \left(\frac{H}{G}\right)^{1/(q-p)}.$$

Con $G = 0.3$, $H = 0.00075$, $q - p = 2$: $r_0 = \sqrt{0.0025} = 0.05$ cm. Esta distancia fija la escala de
todo el modelo: la separación de la red inicial (`dx = r_0`), el corte `r_c`, `rMin` y `r_skin` son múltiplos
de $r_0$.

### `pair_potential_U(r, G, H, p, q)`

**Qué hace.** Devuelve el potencial de par $U(r)$ asociado a la fuerza.

**Construcción.** La fuerza es conservativa, $F(r) = -dU/dr$. Integrando término a término
(con $p, q > 1$):

$$U(r) = -\int F\,dr = -\frac{G}{(p-1)\,r^{p-1}} + \frac{H}{(q-1)\,r^{q-1}}.$$

Con $p=3$, $q=5$: $U(r) = -G/(2r^2) + H/(4r^4)$. Los exponentes bajan en uno al integrar; no aparece ningún
factor extra porque el vector unitario de la fuerza solo da la dirección (corrección C10). Por eso la celda 6
exige `assert p > 1 and q > p`.

### `well_depth(G, H, p, q, r_cut)`

**Qué hace.** Devuelve la profundidad $\varepsilon$ del pozo de potencial, medida desde el corte:
$\varepsilon = U(r_c) - U(r_0)$.

**Por qué con el corte.** En la simulación el potencial se trunca y desplaza en $r_c$ (ver
`compute_total_energy`), así que la energía necesaria para separar un par desde el equilibrio hasta "no
interactuar" es $U(r_c) - U(r_0)$ y no $-U(r_0)$. Con los valores actuales $\varepsilon \approx 6.33$.

**Para qué sirve.** Es la escala de energía de la temperatura reducida

$$T^* = \frac{k_B T}{\varepsilon} = \frac{m\,v_p^2}{3\,\varepsilon},$$

que viene de la equipartición $\tfrac12 m v_p^2 = \tfrac32 k_B T$. Con $T^* \ll 1$ el material es un sólido (gira
como bloque) y la viscosidad no tiene sentido; con $T^* \sim 1$ es un líquido. De ahí los valores
`VISC_VP = 4.0` ($T^* \approx 0.84$) del panel de pruebas.

---

## Celda 13 · `rotor_depth(positions)`

**Qué hace.** Para cada partícula calcula su "profundidad" respecto a las tres superficies del rotor (pared
lateral, cono y tapa), la normal de cada superficie apuntando hacia el fluido, y una máscara que dice qué
partículas quedaron *dentro* del sólido. La usan `keepInside` (para reflejarlas), `run_force_diagnostic` (para
contar choques) y la prueba T0.

**Construcción geométrica.** El rotor es un sólido **convexo**: un cilindro de radio $R_i$ entre $z_0$ y
$z_{top}$ con un cono debajo cuya punta está en $z_f$. Un sólido convexo es la intersección de semiespacios, así
que un punto está dentro si y solo si está del lado interior de **todas** sus superficies. Con
$r = \sqrt{x^2+y^2}$:

1. **Pared lateral.** Dentro si $r < R_i$. Profundidad $d_{lat} = R_i - r$; normal hacia el fluido
   $\hat n_{lat} = (\hat r, 0)$, el vector radial unitario.
2. **Tapa.** Dentro si $z < z_{top}$. Profundidad $d_{top} = z_{top} - z$; normal $\hat n_{top} = (0,0,1)$.
3. **Cono.** En el semiplano $(r, z)$ la generatriz del cono pasa por la punta $(0, z_f)$ y forma el ángulo
   $\alpha$ con el eje $z$: $z = z_f + r\cot\alpha$. El sólido está **arriba** de esa recta. La distancia
   perpendicular de un punto $(r, z)$ a la recta es

   $$d_{cono} = (z - z_f - r\cot\alpha)\,\sin\alpha,$$

   La justificación: la recta tiene dirección $(\sin\alpha, \cos\alpha)$ en $(r, z)$, así que su normal unitaria
   hacia el fluido es $(\cos\alpha, -\sin\alpha)$. Proyectando el vector que va de la punta al punto,
   $(r,\, z - z_f)\cdot(\cos\alpha, -\sin\alpha) = -\sin\alpha\,(z - z_f - r\cot\alpha)$, que es menos la
   profundidad: positiva dentro del sólido y negativa en el fluido. En otras palabras, la diferencia vertical
   $z - (z_f + r\cot\alpha)$ multiplicada por $\sin\alpha$ es la distancia perpendicular. La normal 3D hacia el
   fluido (hacia abajo y hacia afuera) es $\hat n_{cono} = (\cos\alpha\,\hat r, -\sin\alpha)$.

`inside_rotor = all(depths > 0)` aplica la intersección de semiespacios. La convexidad garantiza que no hace
falta distinguir por tramos de $z$: arriba de $z_0$ la condición del cono, $r < (z - z_f)\tan\alpha$, es más
débil que $r < R_i$ y se cumple sola; debajo de $z_0$ es la del cono la que manda.

**Detalles.**
- Para partículas sobre el eje ($r < 10^{-12}$) el vector radial no está definido; se asigna $\hat r = (0, 1)$
  arbitrariamente para no dividir entre cero. En el eje solo puede tocarse la tapa o la punta del cono.
- La profundidad **más pequeña** de una partícula dentro del rotor indica la superficie más cercana, que es por
  donde lo más probable es que haya entrado. `keepInside` usa exactamente ese criterio (`argmin`).

---

## Celda 14 · `gen_pp_3d(radius, height, n_layers, spacing, layer_spacing=None)`

**Qué hace.** Construye la configuración inicial: `n_layers` capas horizontales de partículas que llenan el
espacio entre la copa y el rotor. Devuelve las posiciones $(N, 3)$, una lista de colores (rojo/azul según la
paridad de la fila, solo para graficar) y $N$. Con los parámetros actuales (celda del gap, C12) $N = 3\,296$ partículas en 16 capas (en v5, reómetro completo: 1 661 719 en 219; en v4: 16 203 en 47).

**Construcción.**

1. **Una capa** (`generate_layer`): se barre un cuadrado $[-r, r]^2$ (con `radius = R_out`) en filas
   separadas $\Delta y = r_0$ y columnas separadas `spacing` $= r_0$. Las filas impares se desplazan
   `spacing/2` en $x$. Así cada partícula tiene dos vecinas a $r_0$ en su fila y vecinas a
   $\sqrt{(r_0/2)^2 + r_0^2} \approx 1.118\,r_0$ en las filas contiguas: ambas distancias están dentro de
   $r_c = 1.36\,r_0$, y la de la fila es exactamente la de equilibrio, así que la red empieza con fuerzas pequeñas.
2. **Apilado**: la capa $k$ está en $z = k\,dz$ y las capas impares se desplazan otro `spacing/2` en $x$ para
   que una partícula no quede justo encima de otra (apilado alternado, como en un empaquetamiento compacto).
3. **Recorte a la región del fluido**, según la altura de la capa:

   | Región | Condición para conservar el punto |
   | --- | --- |
   | $0 \le z < z_f$ (bajo la punta del cono) | $r^2 \le R_o^2$ |
   | $z_f \le z \le z_0$ (cono) | $r_{cono}^2 \le r^2 \le R_o^2$, con $r_{cono} = (z - z_f)\tan\alpha$ |
   | $z_0 < z \le z_{top}$ (cilindro) | $R_i^2 \le r^2 \le R_o^2$ |
   | $z_{top} < z \le z_{par}$ (sobre la tapa) | $r^2 \le R_o^2$ |

   Se compara con $r^2$ para no sacar raíces en el ciclo.

**Detalles y advertencias.**
- La separación vertical por defecto reparte las capas en toda la altura, pero el notebook siempre pasa
  `layer_spacing = dz` $= 1.3\,r_0$, valor elegido con la prueba de `dz` (celdas 35–36).
- **Con `dz = 1.3 r_0` las capas no interactúan al inicio:** la vecina más cercana en la capa contigua está a
  $\sqrt{(r_0/2)^2 + (1.3\,r_0)^2} \approx 1.393\,r_0 > r_c = 1.36\,r_0$ (verificado numéricamente con la red
  real). La cohesión vertical aparece hasta que las partículas se mueven. Con `dz = 1.2 r_0` la distancia sería
  $1.30\,r_0$ y sí habría interacción desde el principio. Conviene tenerlo presente al interpretar la prueba de
  `dz` y la relajación inicial.
- La separación entre filas usa la variable global `r_0` y no el argumento `spacing`; mientras `spacing = r_0`
  da lo mismo, pero si se cambia `spacing` las filas no cambian.
- Las desigualdades no estrictas ($\le$) dejan pasar puntos que caen justo sobre una pared.
- En v4 el gap tenía solo $(R_o - R_i)/r_0 \approx 2.1$ partículas de ancho. Desde v5 (C11) tiene 10: sobre un
  radio de la región cilíndrica hay 10 partículas entre $R_i$ y $R_o$ (verificado con la red real).
- Desde v6 cada capa se genera con NumPy en lugar de un ciclo de Python (mismos puntos, en el mismo orden).

---

## Celdas 15 y 16 · Listas de Verlet

### Idea (Allen y Tildesley)

Calcular todas las parejas cuesta $O(N^2)$ por paso: con $N \approx 16\,000$ son $\sim 1.3\times10^8$ pares, y con
$N \approx 1.66\times10^6$ (v5) serían $\sim 1.4\times10^{12}$. Pero
cada partícula solo interactúa con las que están a menos de $r_c$. La lista de Verlet guarda, para cada partícula,
las vecinas dentro de un radio un poco mayor, $r_l = r_c + r_{skin}$. Mientras ninguna partícula se haya movido
lo suficiente para que un par de fuera de $r_l$ entre en $r_c$, la lista sigue siendo válida y las fuerzas se
calculan solo sobre ella ($O(N)$ por paso). La lista se reconstruye solo cuando `should_rebuild_list` lo indica.

### Formato de la lista (común a ambas versiones)

Se guarda una **media lista**: para cada $i$ solo los vecinos $j > i$, porque la fuerza de $i$ sobre $j$ se
obtiene de la de $j$ sobre $i$ por la tercera ley de Newton. Los vecinos se almacenan en un solo arreglo
`verlet_neighbors` y un arreglo de punteros `point` indica dónde empiezan los de cada partícula:

$$\text{vecinos de } i = \texttt{verlet\_neighbors[point[i] : point[i+1]]}.$$

Es el formato `POINT`/`LIST` del libro (y el formato CSR de matrices dispersas).

### `build_verlet_list_mod_numba(positions, r_cutoff, skin_thickness)` (celda 15, por celdas desde v5)

**Problema que resuelve (C11).** La lista de Verlet ahorra calcular fuerzas con todos los pares, pero *construirla*
revisando todos los pares sigue costando $O(N^2)$. Con 16 000 partículas eran 0.35 s; con 1.66 millones serían horas
por reconstrucción, y la lista se reconstruye cada ~13 pasos.

**Idea: celdas enlazadas** (*linked cells*, Allen y Tildesley). Se divide la caja que contiene a las partículas en
celdas cúbicas de lado $\ge r_l = r_c + r_{skin}$. Si dos partículas están a menos de $r_l$, sus celdas son la misma o
vecinas (las $3^3 = 27$ celdas que la rodean, incluida ella misma). Basta entonces revisar, para cada $i$, las
partículas de esas 27 celdas: el costo es $O(N)$.

**Construcción.**

1. **Malla:** con los mínimos y máximos de las coordenadas se calcula el número de celdas por eje,
   $n_k = \lfloor (\max - \min)/r_l \rfloor + 1$, y la celda de cada partícula.
2. **Ordenamiento por celdas** (*counting sort*): `cell_start[c]` dice dónde empiezan las partículas de la celda
   $c$ en `cell_members`. Así las partículas de una celda quedan contiguas, sin listas de Python.
3. **Conteo:** para cada $i$ se recorren las 27 celdas vecinas y se cuentan los $j > i$ con
   $|\vec r_i - \vec r_j|^2 < r_l^2$.
4. **Punteros:** igual que antes, `point[i+1] = point[i] + counts[i]`; el total de pares es `point[n-1]`.
5. **Llenado:** se recorre otra vez y se escriben los vecinos de cada $i$; al final se **ordenan** por $j$
   creciente. Con eso el resultado es *idéntico* al de la versión $O(N^2)$, no solo equivalente: mismas fuerzas sumadas
   en el mismo orden y, por tanto, la misma trayectoria bit a bit.

**Verificación.** La prueba T0b compara la versión por celdas con la de fuerza bruta en 3000 puntos aleatorios.
Además, con `GAP_PARTICLES = 2.11` (la geometría de v4), 300 pasos de `run_phase` dan exactamente la misma energía
cinética que v4. Con la red de v5 la construcción tarda ~2 s y una evaluación de fuerzas ~0.25 s.

**Advertencia (igual que antes).** La última partícula no tiene vecinos "por delante", así que `point[n]` se queda en
0. El total de pares está en `point[n-1]`, no en `point[n]`; todas las funciones del notebook lo usan así y los
ciclos de fuerzas recorren solo `range(n-1)`.

### `build_verlet_list_bruteforce_numba(...)` (celda 15)

Es la versión anterior, $O(N^2)$, en dos recorridos compilados: cuenta los pares $i < j$ dentro de $r_l$, calcula
los punteros con una suma acumulada y llena `verlet_neighbors` con un cursor por partícula. Ya no se usa en la
simulación; se conserva como referencia para la prueba T0b y porque es la forma más directa de entender la técnica.

### `build_verlet_list_mod(...)` (celda 16, deprecada)

Misma lista, en Python con NumPy: para cada $i$ calcula de golpe las distancias a todas las $j > i$ y guarda las
que están dentro de $r_l$. Es más legible y sirve para entender la técnica, pero es mucho más lenta; la
simulación usa la versión de numba.

---

## Celda 17 · Convención $\vec r_{ij} = \vec r_i - \vec r_j$ y ley de Greenspan

La fuerza que la partícula $j$ ejerce sobre la $i$ es

$$\vec F_{ij} = \left(-\frac{G}{r^{p}} + \frac{H}{r^{q}}\right)\frac{\vec r_i - \vec r_j}{r}, \qquad r = |\vec r_i - \vec r_j|.$$

- $\frac{\vec r_i - \vec r_j}{r}$ es el vector unitario que apunta **de $j$ hacia $i$**.
- Si $r < r_0$ domina el término $H/r^q$: el factor es positivo y $i$ es empujada lejos de $j$ (**repulsión**).
- Si $r > r_0$ domina $-G/r^p$: el factor es negativo y $i$ es jalada hacia $j$ (**atracción**).
- $|\vec F_{ij}| = |-G/r^p + H/r^q|$, exactamente la ley de la tesis.

**Historial.** En el notebook original el factor tenía el signo invertido, $G/r^p - H/r^q$, que con
$\vec r_i - \vec r_j$ daba atracción a corta distancia y hacía colapsar la red (C1). Además el vector no se dividía
entre $r$, así que se simulaba en realidad $|\vec F| = -G/r^{p-1} + H/r^{q-1}$, la ley con exponentes 2 y 4 (C10).
$r_0$ era el mismo, pero no la profundidad del pozo, la rigidez del par ni el paso de tiempo seguro.

---

## Celda 18 · `_lj_force_scalar_numba(body1, body2, r_cutoff, r_min, exponent_p, exponent_q, G, H)`

**Qué hace.** Devuelve las tres componentes de $\vec F_{ij}$, la fuerza sobre `body1` ($i$) debida a `body2`
($j$). Es el núcleo de toda la dinámica: la llaman `_compute_net_forces_numba` y la prueba T1.

**Construcción, línea por línea.**

1. `dx, dy, dz = body1 - body2`: componentes de $\vec r_i - \vec r_j$.
2. **Corte:** si $r^2 > r_c^2$ la fuerza es cero (interacción de corto alcance). Si $r^2 < 10^{-12}$ también
   (dos partículas en el mismo punto: la dirección no está definida y se evita un `NaN`).
3. **Distancia mínima:** si $r <$ `rMin`, se usa `rMin` para evaluar el factor. Así la fuerza no puede
   crecer sin límite si dos partículas casi se encuentran (por ejemplo, tras un paso de tiempo demasiado grande).
4. **Potencias inversas sin `**`:** un ciclo multiplica `inv_distance` $q$ veces y guarda el valor cuando el
   exponente vale $p$. Se obtienen $r^{-p}$ y $r^{-q}$ con $q$ multiplicaciones, sin llamar a `pow`, que es más
   caro. Esto **requiere que $p$ y $q$ sean enteros** (lo son: 3 y 5).
5. `force_scale = (-G*inv_r_p + H*inv_r_q) * inv_distance`: el factor de Greenspan dividido entre $r$ (C10).
6. Se devuelve `(dx, dy, dz) * force_scale` $= \left(-G/r^p + H/r^q\right)\,(\vec r_i - \vec r_j)/r$.

**Comportamiento bajo `rMin`.** Para $r <$ `rMin` el factor se evalúa en `rMin`, pero el vector
$(\vec r_i - \vec r_j)$ no se modifica, así que $|\vec F| = F(r_{Min})\,r/r_{Min}$: la fuerza baja linealmente
hacia cero y es **continua** en `rMin`. `compute_total_energy` usa el potencial cuadrático correspondiente.

**Por qué recibe todo como argumento.** Numba compila la función la primera vez que se llama y *congela* los
valores de las variables globales que lea. Pasando $G, H, p, q$, `r_c` y `rMin` como argumentos, un cambio de
parámetros (barridos E6 y E7) sí llega al kernel.

**Advertencia: la fuerza no se anula en $r_c$.** En $r_c = 0.068$ cm, $F(r_c) \approx -438$ (atractiva): el corte
es *truncado*, no *desplazado en fuerza*. Cuando un par cruza $r_c$ la fuerza salta, lo que introduce un pequeño
error en la conservación de la energía. La energía potencial sí se desplaza para que $U$ sea continua (ver
`compute_total_energy`).

## Celda 19 · `lj_force_scalar(body1, body2)`

Misma fuerza en Python puro, leyendo `r_c`, `rMin`, $G, H, p, q$ de las variables globales y devolviendo un
`np.array`. No se usa en la simulación; es la **versión de referencia**: la prueba T1 comprueba que numba y Python
dan lo mismo, lo que descarta errores de compilación o de tipos.

## Celda 20 · `compute_net_forces_verlet_mod(positions, verlet_neighbors, point, r_cutoff)`

**Qué hace.** Fuerza neta sobre cada partícula, en Python, recorriendo la lista de Verlet.

**Construcción.** Para cada $i$ y cada vecino $j$ de su media lista, si están dentro de $r_c$ se calcula
$\vec F_{ij}$ una sola vez y se aplica la **tercera ley de Newton**:
`forces[i] += f` y `forces[j] -= f`. Así cada par se evalúa una vez y no dos. Es la versión ilustrativa del
kernel compilado de la celda 22.

---

## Celda 22 · `_compute_net_forces_numba(positions, verlet_neighbors, point, r_cutoff, r_min, exponent_p, exponent_q, G, H)`

**Qué hace.** Kernel compilado que devuelve $\vec F_i = \sum_{j} \vec F_{ij}$ (solo fuerzas entre pares) para
todas las partículas. Es la función más llamada de la simulación (una vez por paso).

**Construcción.** El mismo doble ciclo de la celda 20, con componentes escalares en vez de vectores de NumPy
(en numba las operaciones escalares dentro de ciclos son mucho más rápidas que crear arreglos pequeños). Antes de
llamar a la fuerza se vuelve a comprobar $r^2 < r_c^2$: la lista incluye pares hasta $r_c + r_{skin}$, y los que
están en la piel no interactúan todavía.

**Por qué no incluye la gravedad (C2).** Antes la gravedad $-m g\,\hat z$ se sumaba aquí dentro, leyendo `m` y `g`
globales. Numba los congelaba al compilar: cambiar `g` en la prueba de flotación no tenía efecto. Ahora el kernel
solo suma pares y la gravedad se agrega fuera, en Python, con los valores actuales.

## Celda 23 · Fuerza neta, aceleraciones y energía

### `compute_net_forces_verlet_mod_numba(positions, verlet_neighbors, point, r_cutoff)`

Envoltura que llama al kernel con los parámetros globales actuales y suma la gravedad:
$\vec F_i = \sum_j \vec F_{ij} - m g\,\hat z$. Devuelve **fuerzas**, no aceleraciones; la simulación divide entre
$m$ una sola vez (C6: antes se dividía dos veces, lo que no se notaba porque $m = 1$).

### `accelerations(positions, neighbors, point, masses, g_ext)`

$\vec a_i = \vec F_i / m_i - g_{ext}\,\hat z$, con **una masa por partícula** y una gravedad propia de la fase.
La usan `run_phase` y las pruebas; la necesita la prueba de flotación, donde una partícula pesada ($m=10$) y una
ligera ($m = 0.1$) conviven con las demás ($m = 1$). La gravedad se resta directamente a la aceleración porque
$m_i g / m_i = g$ no depende de la masa.

### `compute_total_energy(positions, velocities, verlet_neighbors, point, r_cutoff)`

**Qué hace.** Devuelve un diccionario con la energía cinética, la gravitacional, la de pares y la total. Sirve
para verificar el integrador (con paredes elásticas y sin rotor la energía total debe conservarse) y para la
prueba de `dz`.

**Construcción.**

1. $K = \tfrac12 m \sum_i |\vec v_i|^2$ y $U_g = m g \sum_i z_i$.
2. **Pares sin ciclos de Python:** a partir del formato de la lista se reconstruye el índice $i$ de cada par con
   `np.repeat(np.arange(N-1), np.diff(point[:N]))` (la partícula $i$ se repite tantas veces como vecinos tiene)
   y el índice $j$ es `verlet_neighbors[:pair_count]`. Con eso se calculan todas las distancias de golpe y se
   conservan solo las de $r < r_c$.
3. **Potencial desplazado:** cada par aporta $U(r) - U(r_c)$, de modo que la energía de un par es cero justo en
   el corte y no salta cuando el par sale de la interacción.
4. **Bajo `rMin`:** como ahí la fuerza es lineal, $F(r) = F(r_{Min})\,r/r_{Min}$, su potencial es cuadrático:

   $$U(r) = U(r_{Min}) - \frac{F(r_{Min})}{2\,r_{Min}}\left(r^2 - r_{Min}^2\right), \qquad r < r_{Min},$$

   que es lo que calcula `min_force_scale` $= -F(r_{Min})/r_{Min}$. Es continuo en `rMin` y su derivada
   reproduce exactamente la fuerza del kernel, así que la energía es consistente con la dinámica simulada.

**Advertencia.** Solo cuenta pares que están en la lista de Verlet. Es correcto mientras la lista sea válida
(todo par con $r < r_c$ está en la lista), que es justo lo que garantiza `should_rebuild_list`.

### `energy_state(positions, velocities, neighbors, point, masses, g_ext)`

Lo mismo con masas por partícula: $K = \tfrac12\sum_i m_i|\vec v_i|^2$, $U_g = g_{ext}\sum_i m_i z_i$ y la energía
de pares de `compute_total_energy`. Devuelve la tupla $(K, U_g, U_{pares})$.

---

## Celda 24 · `should_rebuild_list(current_pos, last_build_pos, skin_thickness)`

**Qué hace.** Decide si hay que reconstruir la lista de Verlet.

**Construcción (criterio de Allen y Tildesley).** Sea $\delta_k$ el desplazamiento de cada partícula desde la
última reconstrucción. Un par $(i, j)$ que no estaba en la lista estaba a más de $r_c + r_{skin}$; para que ahora
esté a menos de $r_c$ su distancia tuvo que disminuir más de $r_{skin}$, y eso solo es posible si
$\delta_i + \delta_j > r_{skin}$ (desigualdad del triángulo). El peor caso posible es que las dos partículas que más
se movieron lo hayan hecho una hacia la otra, así que basta comprobar

$$\delta_{(1)} + \delta_{(2)} > r_{skin},$$

con los dos mayores desplazamientos. Es un criterio **conservador** (nunca deja pasar un par) y barato:
`np.partition` encuentra los dos mayores en $O(N)$ sin ordenar todo el arreglo.

**Advertencia.** Una reflexión en una pared cambia la posición de golpe; el desplazamiento se mide contra la
posición ya corregida, que es la que importa para las fuerzas, así que el criterio sigue siendo válido.

---

## Celda 25 · `apply_boundary_velocity_filter_3D(positions, velocities, threshold=0.01*dx, omega_wall=None)`

**Qué hace.** En $t = 0$ asigna a las partículas pegadas al rotor (a menos de `threshold` de la pared lateral, del
cono o de la tapa) la velocidad de la pared, $\vec v = \vec\Omega \times \vec r = (-\Omega y,\; \Omega x,\; 0)$.
Devuelve las velocidades modificadas y la máscara de partículas ajustadas.

**Por qué.** Es la condición de **no deslizamiento** en el instante inicial: el fluido en contacto con una pared
se mueve con ella. Después, `keepInside` mantiene esa condición en cada choque (con `damp_t = 0`).

**Construcción.** Se reutilizan las mismas distancias que en `rotor_depth` (radial para la pared lateral,
perpendicular al cono con la fórmula $d_{cono} = (z - z_f - r\cot\alpha)\sin\alpha$, vertical para la tapa), cada una
limitada a su tramo de $z$ o de $r$. Si `omega_wall` es `None` se usa `omega` cuando `RUN_INNER_CYLINDER_TEST` está
activo y 0 en otro caso.

**Advertencia.** En Python los valores por defecto se evalúan **una vez**, cuando se ejecuta el `def`. El valor
`threshold = 0.01*dx` queda fijo con el `dx` de ese momento; si un barrido cambia `dx` después, hay que pasar
`threshold` explícitamente (las funciones del notebook ya lo hacen). Lo mismo ocurre en
`getInitialVelocities3D`. Con `threshold = 0.01 r_0` la franja es muy delgada, así que normalmente se ajustan
pocas partículas: el mensaje de `getInitialVelocities3D` lo reporta.

---

## Celdas 26–27 · `keepInside(...)` y `_add_torque(...)`

### `keepInside(position, velocity, newPosition, newVelocity, omega_wall=None, masses=None, torque=None)`

**Qué hace.** Después del *drift*, devuelve a la región del fluido toda partícula que haya atravesado una pared y
corrige su velocidad como en un choque. Opcionalmente mide el momento angular que cada superficie entrega al
fluido. Es la función que impone la geometría del reómetro.

**Estructura.** Copia la entrada en `newPosition` / `newVelocity` y aplica tres correcciones en orden.

#### 1. Fondo $z = 0$ y superficie superior $z = z_{par}$

Una partícula fuera de $[0, z_{par}]$ se **refleja como en un espejo**. Para cubrir el caso (raro) de que haya
cruzado más de una vez en un paso, se "desdobla" el intervalo: `np.mod(z, 2 z_par)` lleva $z$ a $[0, 2z_{par})$ y la
mitad superior se refleja con $2 z_{par} - z$. El número de cruces decide el signo de $v_z$ (cada cruce lo invierte)
y la velocidad se multiplica por `damp` una vez por cruce. Estas paredes son horizontales: no cambian $L_z$, por eso
no aportan torca.

#### 2. Copa $r = R_o$ (pared fija)

Para las partículas con $r^2 > R_o^2$:

- **Posición:** reflexión radial, $r \to 2R_o - r$, conservando el ángulo (C3: se usa $r = \sqrt{r^2}$; antes se
  usaba $r^2$ como si fuera $r$ y las partículas reflejadas salían disparadas, inyectando energía).
- **Velocidad:** se descompone en la base local $\hat n = (x, y)/r$, $\hat t = (-y, x)/r$:
  $v_n \to -\,\text{damp}\; v_n$ (rebote con pérdida) y $v_t \to \text{damp\_t}\; v_t$ (fricción con la pared,
  C4). $v_z$ no cambia. Con `damp_t = 0` la pared detiene el movimiento tangencial: no deslizamiento.

#### 3. Rotor (lateral, cono y tapa; pared que gira)

- **Posición:** con `rotor_depth` se detectan las partículas dentro del sólido, se elige la superficie más
  cercana (menor profundidad $d$) y se refleja la partícula a lo largo de su normal: $\vec r \to \vec r + 2d\,\hat n$.
  Cerca de las aristas (unión cono–cilindro o cilindro–tapa) una reflexión puede dejar la partícula dentro por la
  otra superficie; por eso se repite hasta 3 veces.
- **Velocidad (una sola vez por partícula):** el choque se resuelve en el **sistema de referencia de la pared**,
  que en el punto de contacto se mueve con $\vec v_{pared} = \vec\Omega\times\vec r_c = (-\Omega y_c, \Omega x_c, 0)$.
  Con $\vec v_{rel} = \vec v - \vec v_{pared}$, separada en $v_n = \vec v_{rel}\cdot\hat n$ y
  $\vec v_t = \vec v_{rel} - v_n\hat n$:

  $$\vec v' = \vec v_{pared} + \text{damp\_t}\;\vec v_t - \text{damp}\; v_n\,\hat n.$$

  Es la misma regla que en la copa, pero relativa a una pared en movimiento. Con `damp_t = 0` la partícula sale
  con la velocidad tangencial de la pared: así el rotor **arrastra** al fluido y se genera el flujo de Couette.

#### Medición de la torca (C5) · `_add_torque(torque, key, pos, dv, mass)`

Si se pasa un diccionario `torque`, en cada choque se acumula el momento angular axial que la pared entrega al
fluido:

$$\Delta L_z = \sum_i m_i\,(x_i\,\Delta v_{y,i} - y_i\,\Delta v_{x,i}),$$

la componente $z$ de $\sum m_i\,\vec r_i\times\Delta\vec v_i$, separado por superficie (`rotor_lateral`, `rotor_cono`,
`rotor_tapa`, `copa`). Dividido entre $h$ (o entre el tiempo de promediado) es la torca sobre el fluido. En estado
estacionario el fluido no acumula momento angular, así que $M_{rotor} \approx -M_{copa}$; esa es la prueba E3, y
con $M$ se calculan el esfuerzo $\tau$ y la viscosidad $\mu$.

**Parámetros añadidos.** `omega_wall` fija la velocidad del rotor sin tocar variables globales (lo usan
`run_phase` y los barridos) y `masses` permite masa por partícula en la torca.

**Advertencias.**
- En el fondo y la superficie superior solo se amortigua la componente normal; la tangencial no se toca
  (deslizamiento perfecto). Es una elección de modelo distinta de la de la copa y el rotor.
- La reflexión especular sobre la normal es exacta para planos; sobre el cilindro y el cono es una aproximación de
  primer orden, buena mientras el desplazamiento por paso sea mucho menor que $R_i$.

---

## Celda 28 · `getInitialVelocities3D(num_particles, positions, threshold=0.01*dx, speed=None, omega_wall=None)`

**Qué hace.** Asigna a cada partícula una velocidad de magnitud `speed` (por defecto `vp`) en una dirección
aleatoria uniforme sobre la esfera, y luego aplica `apply_boundary_velocity_filter_3D`.

**Construcción: direcciones uniformes.** Tomar los dos ángulos esféricos uniformes **no** da direcciones uniformes:
se amontonarían en los polos. El elemento de área de la esfera es $dA = \sin\phi\,d\phi\,d\theta$, así que lo que
debe ser uniforme es $\cos\phi$ en $[-1, 1]$. Por el método de la transformada inversa:

$$\theta \sim U[0, 2\pi), \qquad \phi = \arccos(1 - 2u),\; u \sim U[0,1),$$

y $\vec v = v_p(\sin\phi\cos\theta,\; \sin\phi\sin\theta,\; \cos\phi)$. Así el momento total es cero en promedio y no
hay dirección preferida.

**Advertencias.**
- Todas las partículas empiezan con la **misma rapidez** (no una distribución de Maxwell–Boltzmann); las colisiones
  la termalizan en pocos periodos de oscilación. La energía cinética inicial sí es la que corresponde a
  $T^* = m v_p^2/(3\varepsilon)$.
- La red inicial no está en el mínimo de energía: al relajarse libera energía potencial y calienta el sistema (en
  una corrida corta, de $K \approx 0$ a $T^* \approx 0.36$ en 600 pasos). Para fijar la temperatura está el termostato
  (C7).

---

## Celdas 29–30 · Prueba T0: geometría del rotor

Cuatro puntos con respuesta conocida: el centro del cono y el del cilindro (dentro), uno a 0.01 cm de la pared
lateral y otro 0.01 cm sobre la tapa (fuera). Si `rotor_depth` los clasifica mal, ninguna reflexión en el rotor es
confiable. Criterio: el `assert` pasa.

**T0b (C11):** genera 3000 puntos aleatorios en una caja del tamaño del reómetro y comprueba que la lista de Verlet
por celdas es idéntica (mismos vecinos, mismo orden, mismos punteros) a la de fuerza bruta.

## Celdas 31–32 · Prueba T1: ley de fuerza de Greenspan

Con dos partículas aisladas comprueba cuatro cosas:

1. **Signo:** en $r = 0.8\,r_0$ repulsión, en $r_0$ cero y en $1.2\,r_0$ atracción.
2. **Magnitud:** la fuerza del kernel coincide con $-G/r^p + H/r^q$ (C10) y con la versión en Python.
3. **Potencial:** la derivada numérica $-\,[U(r+\delta) - U(r-\delta)]/(2\delta)$ con `pair_potential_U` coincide con
   la fuerza; es decir, fuerza y energía son consistentes.
4. **Dinámica:** el par, soltado en reposo en $0.9\,r_0$ e integrado 3000 pasos con el mismo Leap-Frog, oscila
   alrededor de $r_0$ sin salir de $r_c$ y conserva $K+U$ (variación relativa $< 10^{-2}$).

Como referencia, el periodo de esa oscilación (impreso en la celda 9) es
$T = 2\pi\sqrt{\mu/k}$, con masa reducida $\mu = m/2$ y rigidez
$k = -dF/dr|_{r_0} = qH/r_0^{q+1} - pG/r_0^{p+1} = 9.6\times10^{4}$: $T \approx 0.0143$ s $\approx 143$ pasos de
$h = 10^{-4}$ s. El Leap-Frog es estable mientras $\omega h < 2$ (unos 3 pasos por periodo, con
$\omega = 2\pi/T$); con ~143 pasos por periodo se está muy lejos de ese límite y el error de energía es pequeño,
lo que justifica el `h` actual para pares cerca del equilibrio. Pares mucho más comprimidos son más rígidos y
oscilan más rápido; eso es lo que vigila el diagnóstico contra `dt`.

---

## Celdas 33–34 · Diagnóstico de fuerzas contra `dt`

### `diagnose_force_state(positions, velocities, neighbors, point, acceleration, dt)`

**Qué hace.** Toma una "foto" del estado y devuelve indicadores de si el paso de tiempo es adecuado:

| Clave | Cálculo | Interpretación |
| --- | --- | --- |
| `speed_max`, `speed_rms` | máximo y media cuadrática de $\lvert\vec v_i\rvert$ | Velocidades anómalas indican inyección de energía |
| `acceleration_max`, `_rms`, `_p99` | de $\lvert\vec a_i\rvert$ | El percentil 99 distingue un caso aislado de un problema general |
| `min_pair_distance`, `pairs_below_rMin` | sobre los pares activos | Pares bajo `rMin` = partículas que se "atravesaron" |
| `max_pair_force`, `max_pair_i/j/distance` | el par con mayor fuerza | Localiza el origen del problema |
| `max_step_displacement_over_rMin` | $h\,v_{max}/r_{Min}$ | Debe ser $\ll 1$: ninguna partícula debe avanzar `rMin` en un paso |
| `dt_over_acceleration_scale` | $h / \sqrt{2r_{Min}/a_{max}}$ | $\sqrt{2r_{Min}/a}$ es el tiempo en que la aceleración máxima mueve una partícula `rMin` desde el reposo ($x = \tfrac12 a t^2$); el cociente debe ser $< 1$ |

Las fuerzas de par se recalculan aquí con `displacement = r_j - r_i` y el factor `G/r^p - H/r^q`: los dos signos
están invertidos respecto al kernel, así que el producto es el mismo $\vec F_{ij}$ (y también se divide entre $r$,
C10).

### `run_force_diagnostic()`

Para cada multiplicador de `FORCE_DIAGNOSTIC_DT_MULTIPLIERS` (1, 1/2, 1/4) repite **la misma** configuración inicial
(misma red y misma semilla aleatoria) durante `FORCE_DIAGNOSTIC_DURATION` segundos con `dt = h·mult`. En cada paso
cuenta los choques con cada superficie (sondeando una copia de las posiciones con `rotor_depth` antes de
`keepInside`), registra si se reconstruyó la lista de Verlet y escribe una fila de `diagnose_force_state` en un CSV
por `dt` (`force_diagnostic_h_<dt>.csv`).

**Criterio.** Si los indicadores **convergen** al reducir `dt` (los de `h` y `h/2` se parecen), el paso es
suficiente y las velocidades altas son físicas. Si cambian mucho, el problema era el paso de tiempo. Las
reconstrucciones de la lista en casi todos los pasos indican partículas demasiado rápidas.

**Advertencia.** Aquí y en la prueba de `dz` la salida de `compute_net_forces_verlet_mod_numba` (una fuerza) se usa
directamente como aceleración, sin dividir entre $m$. Con $m = 1$ es lo mismo; si se cambia $m$ habría que dividir
(como hace la simulación, C6).

---

## Celdas 35–36 · Prueba de energía contra la separación entre capas `dz`

**Propósito.** Elegir `DZ_FACTOR` entre (1.2, 1.3, 1.4) para que la red inicial esté lo más cerca posible del
equilibrio.

**Construcción.** Para cada factor genera la red con `gen_pp_3d`, fija la semilla (las mismas velocidades
iniciales para todos los casos, para que la comparación sea justa), integra `totalSteps` pasos con $\Omega = 0$ y
registra $K$ en cada paso y la energía mecánica $K + U_g + U_{pares}$ cada `frameIterSep` pasos. Ajusta una recta a
$K(t)$ y reporta su pendiente, el cambio porcentual de $K$, el cambio de la energía total y cuántas partículas
rebasaron $z_{par}$. Grafica ambas energías contra el tiempo.

**Criterio.** El `dz` con menor crecimiento de $K$ (menos energía potencial liberada al relajarse) y menor deriva de
la energía total es el más cercano al equilibrio. Recordar lo dicho en `gen_pp_3d`: con 1.3 y 1.4 las capas
empiezan sin interactuar entre sí, con 1.2 sí interactúan.

---

## Referencias

- D. Greenspan, *Discrete Numerical Methods in Physics and Engineering* (ley de fuerza y Leap-Frog).
- M. P. Allen y D. J. Tildesley, *Computer Simulation of Liquids*, 2.ª ed. (2017): listas de Verlet y criterio de
  reconstrucción.
- ISO 3219 / sistema Physica Z3-DIN: geometría del reómetro de cilindros coaxiales con rotor cónico.
