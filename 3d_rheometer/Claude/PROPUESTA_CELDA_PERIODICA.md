# Partículas en el gap y propuesta de celda periódica

**Tesis:** simulación de flujo de Couette en un reómetro de cilindros coaxiales (Z3-DIN, ISO 3219) con dinámica de
partículas de Greenspan. **Notebook:** `3d_rheometer/Claude/3d_rheometer.ipynb` (`claude-v6`).

## 1. Problema

Con la geometría anterior ($R_i = 0.60$ cm, $R_o = 0.7055$ cm, $r_0 = 0.05$ cm) caben solo **2.1 partículas a lo
ancho del gap** ($N = 16\,203$ en total). Con 2 capas no hay perfil $v_\theta(r)$ que medir ni un fluido continuo
del cual obtener una viscosidad.

## 2. Por qué se necesitan al menos 10 partículas en el gap

1. **La viscosidad es una propiedad del continuo.** En simulaciones de partículas de fluidos confinados, en canales
   estrechos la viscosidad no se describe con una relación constitutiva lineal y local, y el comportamiento de
   Navier-Stokes se recupera al ensanchar el canal (Travis, Todd y Evans, 1997). Experimentalmente, la
   hidrodinámica continua vale para confinamientos mayores que unos diez diámetros moleculares (Bocquet y Charlaix,
   2010).
2. **Junto a una pared el fluido se ordena en capas** de espesor $\sim r_0$. Con 2 partículas en el gap todo el
   fluido es "capa de pared".
3. **ISO 3219 calcula $\tau$, $\dot\gamma$ y $\eta$ suponiendo un fluido continuo en el gap** (ecuaciones A.1–A.3
   y nota 7: el gap estrecho, $\delta < 1.2$, hace que la viscosidad representativa difiera menos de 3.5 % de la
   verdadera). Esa suposición exige muchas partículas a lo ancho.
4. **La ruta local** ($\tau(r)$ con $\dot\gamma(r) = -r\,d(v_\theta/r)/dr$) necesita varios puntos del perfil.

## 3. Por qué cambiar $G$, $H$, $r_0$, $r_{Min}$ o $dz$ no reduce el número de partículas

**Paso 1. La norma fija las proporciones.** ISO 3219, anexo A.3 (geometría estándar):
$\delta = r_e/r_i = 1.0847$, $L/r_i = 3$, $L'/r_i = 1$, $L''/r_i = 1$, $r_s/r_i = 0.3$, cono de 120°. Anexo A.4 (otras
geometrías): $\delta \le 1.2$, $L/r_i \ge 3$, $L'/r_i \ge 1$, $90° \le \alpha \le 150°$. El Z3-DIN cumple la
geometría estándar: $r_i = 12.5$ mm, $r_e = 13.555$ mm ($\delta = 1.0844$, gap de 1.055 mm), $L = 37.5$ mm
($L/r_i = 3$), cono de 120°, $C_L = 1.10$.

**Paso 2. La resolución fija el tamaño en unidades de $r_0$.** Si el gap contiene $n_{gap}$ separaciones $r_0$:

$$R_o - R_i = n_{gap}\,r_0 \quad\Rightarrow\quad \frac{R_i}{r_0} = \frac{n_{gap}}{\delta - 1}.$$

**Paso 3. El volumen escala con $R_i^3$.** Como todas las longitudes son múltiplos de $R_i$, $V = c\,R_i^3$ con $c$
fijo por la norma. El número de partículas es

$$N = \rho^*\,\frac{V}{r_0^3} = \rho^*\,c\left(\frac{n_{gap}}{\delta - 1}\right)^3, \qquad \rho^* = \frac{r_0^3}{dx\,dy\,dz}.$$

**Paso 4. Qué hace cada parámetro.**

| Parámetro | Efecto sobre $N$ |
| --- | --- |
| $G$, $H$ | Solo fijan $r_0 = (H/G)^{1/(q-p)}$, la unidad de longitud. Un $r_0$ menor encoge el reómetro en cm, pero no cambia $R_i/r_0$: **$N$ no cambia** |
| $r_{Min}$, $r_c$, $r_{skin}$ | Son múltiplos de $r_0$ y no aparecen en la fórmula: **no cambian $N$** |
| $dz$ | Cambia solo $\rho^*$. Aumentarlo reduce $N$, pero la prueba de equilibrio E0 mostró que con $\rho^* = 0.77$ el fluido ya no llena el reómetro (forma huecos): **hay que reducirlo**, y eso aumenta $N$ |
| $n_{gap}$, $\delta$ | Son los únicos que cambian $N$, pero los fijan la validez física (sección 2) y el Z3-DIN |

Es la ley de estados correspondientes: el potencial solo fija las unidades, y la física (y el número de partículas)
depende de cocientes adimensionales.

**Números** (reómetro completo, $\rho^* = 0.77$):

| Geometría | $n_{gap}$ | $R_i/r_0$ | $N$ |
| --- | --- | --- | --- |
| Anterior ($\delta = 1.1758$) | 2.11 | 12 | 16 203 |
| Anterior ($\delta = 1.1758$) | 10 | 57 | 1 661 719 |
| Z3-DIN ($\delta = 1.0844$) | 10 | 118 | ~11 000 000 |

## 4. Propuesta: celda periódica del gap

**Justificación física.** En régimen laminar, el flujo de Couette entre cilindros es $\vec v = v_\theta(r)\,\hat e_\theta$:
no depende de $\theta$ ni de $z$ (salvo cerca de los extremos). Por eso basta simular **un trozo del anillo** con
fronteras periódicas, que son exactas para ese flujo:

- **En $\theta$:** una partícula que sale por una cara del sector entra por la otra **girada** $\Delta\theta$
  alrededor del eje (se giran posición y velocidad). Se conserva el momento angular $L_z$.
- **En $z$:** traslación de altura $H_z$, como en las condiciones periódicas estándar (Allen y Tildesley).

**Celda propuesta:** $\delta = 1.0844$ (Z3-DIN), gap de $10\,r_0$, arco de $20\,r_0$ medido en $R_i$
($\Delta\theta = 9.67°$) y altura $H_z = 16\,dz$. Resultado: **$N = 3\,296$ partículas**, en vez de unos 11 millones.

| Se conserva | Se pierde |
| --- | --- |
| $\delta$ y curvatura exactas del Z3-DIN | Fondo, cono y tapa: $C_L = 1$ por construcción |
| $n_{gap} = 10$ | Comparación directa con $C_L = 1.10$ de la norma |
| Fórmulas A.1–A.3 de ISO 3219 (Margules, $\tau_{rep}$, $\dot\gamma_{rep}$) con la torca de la pared lateral; la torca del sector se multiplica por $2\pi/\Delta\theta$ | |

**Condiciones de validez.**
1. El arco y $H_z$ deben ser al menos $2(r_c + r_{skin}) = 3.7\,r_0$, para que una partícula no interactúe con su
   propia imagen (se usan 20 y $16\,dz$).
2. **Los resultados no deben depender del tamaño de la celda.** La prueba E7 repite la medición con el arco y la
   altura al doble.
3. **El flujo debe ser laminar**, por debajo de la inestabilidad de Taylor (Taylor, 1923). Se verifica con el
   número de Reynolds una vez medida $\mu$.
4. Las velocidades del rotor se fijan con la tasa de corte reducida $\dot\gamma^* = \dot\gamma\,t_0$, entre 0.05 y
   0.8, para quedarse en el régimen newtoniano de un líquido simple.

**Verificación ya hecha:**
- La lista de vecinos es idéntica a una búsqueda de fuerza bruta con imágenes.
- $\vec F = -\nabla U$ en las partículas junto a las caras periódicas.
- A $T^* \approx 3.4$ la densidad es uniforme en $\theta$ y en $r$: las caras no se notan.
- Con paredes elásticas la energía se conserva al 1.4–1.6 % de $K$ en 9 000 pasos.
- Con `GEOMETRY_MODE = "completo"` el código reproduce exactamente la versión anterior.
- Costo: 2.2 ms por paso (10 000 pasos en ~22 s).

**Por qué no un sector con fondo, cono y tapa (para medir $C_L$).** Cerca del eje (debajo del cono y sobre la tapa),
el sector es más angosto que el radio de interacción para $r < 2(r_c + r_{skin})/\Delta\theta \approx 1.1$ cm, y
una partícula vería varias imágenes de sí misma. Requiere otro tratamiento y queda fuera de esta propuesta.

## 5. Pendientes para discutir

- **Densidad:** con $\rho^* = 0.77$–1.0 aparecen una burbuja y una capa empobrecida junto a las paredes, de
  espesor $\sim r_0$. Hay que elegir $dz$ (o $\rho^*$) con E0 para que el líquido llene la celda.
- **Paredes:** las paredes solo reflejan (no atraen), así que el líquido se despega de ellas y desliza. Se puede
  evaluar una pared con partículas fijas o una pared térmica.
- **Duración:** el tiempo de difusión de momento a través del gap, $t \sim (R_o - R_i)^2/\nu$, es de varios
  segundos simulados (decenas de miles de pasos). Las corridas de E2–E4 deben durar varias veces ese tiempo.
- **Primera corrida de Couette en la celda** ($\rho^* = 1.0$, $\dot\gamma^*_i = 0.2$, sin deslizamiento en la
  colisión, termostato, 150 000 pasos ≈ 6 min). La maquinaria funciona: se llega al estado estacionario y la torca
  del rotor y la de la copa se equilibran ($M_{rotor} + M_{copa} = 0.4\,\%$ de $M_{rotor}$). Pero el perfil
  tiene **deslizamiento fuerte en ambas paredes**: $v_\theta/(\Omega R_i)$ va de 0.50 a 0.35, contra 0.90 a 0.10
  de la teoría. Por eso la viscosidad de Margules (que supone no deslizamiento) y la local (con el gradiente medido)
  difieren unas 5 veces. Es la consecuencia de los dos puntos anteriores: corregir la pared y la densidad es el
  siguiente paso antes de E4.

## Referencias

- ISO 3219:1993. *Plastics — Polymers/resins in the liquid state or as emulsions or dispersions — Determination of
  viscosity using a rotational viscometer with defined shear rate*. Anexo A (A.1–A.5).
- Hoja técnica del sistema de medición Physica Z3-DIN (cilindros coaxiales, DIN 53019 / ISO 3219).
- Travis, K. P., Todd, B. D. y Evans, D. J. (1997). Departure from Navier-Stokes hydrodynamics in confined liquids.
  *Phys. Rev. E*, 55(4), 4288–4295. https://doi.org/10.1103/PhysRevE.55.4288
- Bocquet, L. y Charlaix, E. (2010). Nanofluidics, from bulk to interfaces. *Chem. Soc. Rev.*, 39, 1073–1095
  (arXiv:0909.0628).
- Allen, M. P. y Tildesley, D. J. (2017). *Computer Simulation of Liquids* (2.ª ed.). Oxford University Press.
- Taylor, G. I. (1923). Stability of a viscous liquid contained between two rotating cylinders. *Phil. Trans. R.
  Soc. A*, 223, 289–343.
- Hirschfelder, J. O., Curtiss, C. F. y Bird, R. B. (1954). *Molecular Theory of Gases and Liquids*. Wiley
  (estados correspondientes, $T^* = k_BT/\varepsilon$).
