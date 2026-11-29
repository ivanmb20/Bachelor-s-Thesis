# Bitácora de versiones — `3d_rheometer/Claude/3d_rheometer.ipynb`

Cada versión del notebook es un commit en la rama `3d-rheometer-work` con una etiqueta (`claude-vN`).
La versión más reciente va arriba. Para ver o recuperar una versión:

```bash
git log --oneline --decorate -- 3d_rheometer/Claude/3d_rheometer.ipynb
git diff claude-v5 claude-v6 -- 3d_rheometer/Claude/3d_rheometer.ipynb
git restore --source=claude-v2 -- 3d_rheometer/Claude/3d_rheometer.ipynb
```

Las claves C1–C14 son las correcciones listadas en la primera celda del notebook.

## claude-v8 — 2026-11-29 · Paredes de Greenspan con no deslizamiento y densidad mayor (C14)
Base: claude-v7.

- **Paredes nuevas** (`WALL_MODEL = "greenspan_langevin"`, solo en la celda periódica):
  - *Fuerza de pared:* la ley de Greenspan sumada sobre un plano de partículas con densidad $\sigma_w = 1/r_0^2$, $f(d) = 2\pi\sigma_w\,d\,[U(d) - U(r_c)]$ (`wall_force_magnitude`, `wall_forces`). Repele a menos de $0.83\,r_0$ y atrae hasta $r_c$: la pared moja y el líquido ya no se despega.
  - *Capa de Langevin* de espesor $r_0$ (`apply_wall_langevin`): la velocidad relaja hacia la de la pared con tasa $\gamma = 1/t_0$ y dispersión $k_BT_w/m$. Da no deslizamiento en promedio y fija la temperatura de pared `WALL_TSTAR`. Su cambio de momento angular cuenta en la torca.
  - La reflexión geométrica queda como respaldo elástico. `run_phase` iguala `WALL_TSTAR` a la temperatura del termostato cuando hay termostato (E1, E4, E5).
- **Barrido de densidad** (20 000 pasos, $\Omega = 0$; $\rho^*$ por bin del gap y coeficiente de variación de la densidad en $\theta$ y $z$):

  | `DZ_FACTOR` | $T^*_w$ | $\rho^*$ interior | cv $\theta$ / $z$ | MSD (1 s) | Lectura |
  | --- | --- | --- | --- | --- | --- |
  | 1.3 | 0.5 | 0.31–1.13 | 0.11 / 0.10 | 6.5 $r_0^2$ | hueco en el centro del gap |
  | 1.1 | 0.5 | 0.81–1.07 | 0.28 / 0.21 | 6.2 $r_0^2$ | heterogéneo (sólido o mezcla) |
  | 1.0 | 0.5 | 1.00–1.05 | 0.22 / 0.19 | 5.7 $r_0^2$ | heterogéneo |
  | 0.9 | 0.5 | 1.04–1.29 | 0.03 / 0.03 | 5.9 $r_0^2$ | difusión lenta |
  | 1.3 | 0.84 | 0.72–0.87 | 0.13 / 0.19 | 34 $r_0^2$ | líquido con huecos |
  | 1.1 | 0.84 | 0.92–0.98 | 0.05 / 0.03 | 28 $r_0^2$ | líquido homogéneo |
  | **1.0** | **0.84** | **1.00–1.11** | **0.01 / 0.01** | **22 $r_0^2$** | **líquido homogéneo (elegido)** |
  | 0.9 | 0.84 | 1.11–1.23 | 0.00 / 0.00 | 19 $r_0^2$ | líquido comprimido |

- **Valores nuevos:** `DZ_FACTOR = 1.0` ($\rho^* = 1$) y `WALL_TSTAR = 0.84`. `N` sigue en 3 296 porque la altura $H_z = 16\,dz$ se encoge con `dz`. `EQ_STEPS = 20 000`.
- **Fase líquida confirmada:** después de E0, el desplazamiento cuadrático medio crece linealmente (23.8, 46.5 y 70.5 $r_0^2$ a 1, 2 y 3 s), así que $D \approx 3.9\,r_0^2/$s; densidad homogénea y $T^* = 0.84$ uniforme.
- **E2 (150 000 pasos, $\dot\gamma^* = 0.2$):** $v_\theta/(\Omega R_{in})$ de 0.82 a 0.16 (Couette: 0.95 a 0.05; v7: 0.65 a 0.27). Deslizamiento junto al rotor de 0.12 (v7: 0.31). La torca es estacionaria ($2.02$, $1.99$ y $2.02\times10^6$ en cuartos sucesivos) y está equilibrada con la copa al 1 %. $\mu$ de Margules = 1131 y $\mu$ local = 1505 (v7: 619 y 1448). La temperatura sube en el centro del gap (0.90 → 0.96): es calor viscoso que sale por las paredes.

## claude-v7 — 2026-11-28 · Gráficas para la celda periódica (C13)
Base: el notebook de Iván del 28 nov, 00:49 (claude-v6 con `totalSteps = 150000`, `ROT_STEPS = 150_000` y la corrida de E2).

- **Perfiles radiales** (`radial_profiles`, `plot_radial_profiles`): densidad reducida $\rho^* = n r_0^3$, temperatura reducida $T^*$ de la velocidad peculiar y $v_\theta/(\Omega R_{in})$ en 10 bins del gap, promediados en la segunda mitad de la corrida. E0 guarda `perfil_radial_omega0.png` (E0 ahora guarda frames) y E2 `perfil_radial_rotacion.png`. Muestran las capas de pared y el deslizamiento.
- **Simulación larga en la celda:** `plot_step` usa `plot_cell_views` (vista superior del sector y corte $r$–$z$ con las partículas coloreadas por $v_\theta$) y `plot_3d_interactive_cell` (nube 3D) cuando `GEOMETRY_MODE = "celda_gap"`. Antes dibujaba el reómetro completo y ninguna partícula.
- `ROT_STEPS` y `VISC_STEPS` = 150 000: varias veces el tiempo de difusión de momento a través del gap.
- Se borraron las salidas guardadas.

## claude-v6 — 2026-11-27 · Celda periódica del gap con la geometría Z3-DIN (C12)
Base: claude-v5. Propuesta explicada en `PROPUESTA_CELDA_PERIODICA.md`.

- **`GEOMETRY_MODE = "celda_gap"`** (nuevo, por defecto): se simula un trozo del gap cilíndrico, periódico en $\theta$ (giro de $\Delta\theta$ de posición y velocidad) y en $z$ (traslación $H_z$). Arco `SECTOR_ARC = 20` $r_0$ en $R_i$ ($\Delta\theta = 9.67°$), `PERIODIC_Z_LAYERS = 16` ($H_z = 16\,dz$). `"completo"` reproduce v5 exactamente.
- **Z3-DIN:** `DELTA = 13.555/12.5 = 1.0844`; con `GAP_PARTICLES = 10`, $R_i = 5.924$ cm y $R_o = 6.424$ cm (Z3-DIN escalado 4.74 veces, mismo potencial).
- **Número de partículas:** 3 296 (el reómetro completo con esta geometría tendría ~11 millones). Costo medido: 2.2 ms por paso.
- **Imágenes periódicas** en la lista de Verlet por celdas, en los kernels de fuerza (`_min_image_d`, fuerza girada de regreso a $j$) y en energía, diagnóstico, vecino más cercano y $g(r)$ (`min_image_vectors`, `pair_displacements`). Nuevas `apply_periodic` (dentro de `keepInside`), `unwrap_frames` (MSD de E1), `remove_seam_overlaps` (`gen_pp_3d`) y `_greenspan_force_d`.
- `gen_pp_3d` vectorizada con NumPy (misma red, mismo orden).
- `rotor_depth`, `apply_boundary_velocity_filter_3D` y `keepInside` sin cono, tapa, fondo ni superficie en la celda; termostato con bins radiales solo en el gap; torca del sector multiplicada por $2\pi/\Delta\theta$.
- **Velocidades del rotor por tasa de corte reducida:** `ROT_OMEGA` y `SWEEP_OMEGA` con $\dot\gamma^*_i = 0.2$ y `FLOW_GAMMA_STAR = (0.05, 0.1, 0.2, 0.4, 0.8)` para E4 (`omega_from_gamma_star`). Con $R_i = 5.9$ cm, las $\Omega$ anteriores daban tasas de corte de 10 a 190 veces mayores.
- `temporary_parameters` pasa a la celda de parámetros; la prueba de `dz` la usa para recalcular $H_z$ con cada `DZ_FACTOR`.
- E7 agrega dos casos de independencia del tamaño de la celda (`SECTOR_ARC=40`, `PERIODIC_Z_LAYERS=32`). P3 (flotación) solo corre en modo completo.
- Pruebas: T0 según el modo; T0b compara la lista periódica con fuerza bruta con imágenes y verifica $\vec F = -\nabla U$ junto a las caras. Además se comprobó: densidad uniforme en $\theta$ a $T^* \approx 3.4$, energía conservada al 1.4–1.6 % de $K$ en 9 000 pasos con paredes elásticas, y Couette estacionario con torcas equilibradas al 0.4 % (con deslizamiento fuerte en las paredes; ver la propuesta).
- Se borraron las salidas guardadas.

## claude-v5 — 2026-11-27 · Gap de 10 partículas con geometría ISO 3219 (C11)
Base: el notebook de Iván del 27 nov, 16:58 (prueba de `dz` con `dz_factors = (1.15, 1.25, 1.35)` y corrida de E0).

- **Radios derivados:** `R_in` y `R_out` ya no se fijan a mano. Los parámetros base son `DELTA = R_out/R_in = 1.1758` (la misma relación que antes) y `GAP_PARTICLES = 10`; `derive_parameters()` calcula $R_{in} = 10\,r_0/(\delta-1) = 2.844$ cm y $R_{out} = 3.344$ cm (antes 0.60 y 0.7055 cm, gap de 2.11 partículas).
- **Geometría ISO 3219:** todas las longitudes escalan con $R_{in}$ ($L = 3R_i$, $L' = R_i$, $L'' = R_i$, cono de 120°). La celda 7 comprueba las condiciones del anexo A.4 ($\delta \le 1.2$, $L/r_i \ge 3$, $L'/r_i \ge 1$, $90° \le$ ángulo $\le 150°$) y se detiene si alguna falla.
- **Número de partículas:** de 16 203 (47 capas) a **1 661 719** (219 capas), ×103. La celda 9 imprime los radios, el volumen de fluido y el $N$ estimado.
- **Lista de Verlet por celdas** (`build_verlet_list_mod_numba`, $O(N)$): idéntica a la anterior, que se conserva como `build_verlet_list_bruteforce_numba`. Nueva prueba T0b que las compara. Con `GAP_PARTICLES = 2.11` el notebook reproduce v4 exactamente.
- **E7:** el caso `dict(R_out=0.75)` (que daba $\delta = 1.25$, fuera de la norma) cambia a `dict(DELTA=1.2)`.
- Se borraron las salidas guardadas (eran de la geometría anterior).
- Costo medido (un núcleo): ~0.9 s por paso, unas 2.5 h por cada 10 000 pasos. Guardar un frame (X y V) ocupa ~80 MB.

## claude-v4 — 2026-11-26 · Fuerza de Greenspan normalizada (C10)
Archivo de origen: `3d_rheometer.ipynb` (versión actual).

- **C10:** el vector de la fuerza se divide entre $r$: $\vec F_{ij} = (-G/r^p + H/r^q)\,\hat r_{ji}$, con $|\vec F| = -G/r^p + H/r^q$, igual que en la tesis. Antes se simulaba en realidad la ley con exponentes $p-1$, $q-1$ (2 y 4).
- Potencial consistente en `pair_potential_U`, `compute_total_energy` y `diagnose_force_state`: $U(r) = -\frac{G}{(p-1)r^{p-1}} + \frac{H}{(q-1)r^{q-1}}$; bajo `rMin` el potencial es cuadrático y continuo.
- `assert 1 < p < q`; se imprime el periodo de oscilación de un par en $r_0$ para elegir `h`.
- Prueba T1 ampliada: signo, magnitud contra Greenspan, $-dU/dr$ numérico y conservación de $K+U$.
- Velocidades térmicas reajustadas a la nueva $\varepsilon \approx 6.33$: `PHASE_VP_LIST = (1e-7, 2, 3, 4, 6)`, `VISC_VP = 4`, `TEMP_VP_LIST = (3, 4, 5, 6)`; E1 reporta la $T^*$ medida.
- `build_verlet_list_mod` (versión en Python puro) marcada como deprecada; se conserva como ilustración de la técnica.

## claude-v3 — 2026-11-26 · Plan de experimentos y correcciones C1–C9
Archivo de origen: `3d_rheometer_respaldo_antes_greenspan.ipynb`.

- **C1:** signo de la fuerza corregido, $\vec F_{ij} = (-G/r^p + H/r^q)(\vec r_i - \vec r_j)$: $H$ repele a corta distancia (antes atraía y la red colapsaba hacia `rMin`).
- **C2:** la gravedad y la masa salen del kernel de numba (`_compute_net_forces_numba`), que ahora solo suma pares; `accelerations` y `energy_state` aceptan masa por partícula.
- **C3–C5:** `keepInside` documentado y ampliado: raíz de $r^2$ en la copa, `damp_t` separado y medición de la torca por superficie (rotor lateral, cono, tapa, copa) con `_add_torque`; acepta `omega_wall` y `masses`.
- **C6:** la aceleración se divide entre $m$ una sola vez en la simulación.
- **C7:** termostato opcional sobre la velocidad peculiar (`thermostat_peculiar`).
- **C8:** avisos de resolución del gap y de temperatura reducida $T^*$; nuevas funciones `pair_potential_U` y `well_depth`.
- **C9:** cada frame guardado corresponde al paso completado $s+1$; los `.bin` van a `OUT_DIR`.
- `derive_parameters()` recalcula las cantidades derivadas para los barridos.
- Panel de activación con un indicador por prueba; pruebas de verificación T0 (geometría del rotor) y T1 (signo de la fuerza).
- Plan de experimentos E0–E7 (equilibrio, fase/MSD, perfil de Couette, balance de torca, curva de flujo, $\mu$ contra $T^*$, contra el potencial y contra la geometría) y P3 (flotación), con sus funciones de post-proceso.

## claude-v2 — 2026-11-25 · Respaldo previo al plan de experimentos
Archivo de origen: `3d_rheometer_respaldo_2026-11-25.ipynb`.

- **Código idéntico a claude-v1.** Solo cambian las salidas guardadas: se borraron las gráficas de las pruebas de equilibrio y de Couette. Es el punto de partida limpio antes de reestructurar el notebook.

## claude-v1 — 2026-11-17 · Primera copia modificada por Claude
Archivo de origen: `3d_rheometer_claude.ipynb`. Base: `3d_rheometer/3d_rheometer.ipynb` (commit `413b4a5`).

- **Pared externa (antecedente de C3):** en `keepInside` se saca la raíz de `r_xy` (que guarda $r^2$) antes de reflejar en $r = R_{out}$. Antes las partículas reflejadas salían disparadas e inyectaban energía.
- **Restitución tangencial (antecedente de C4):** nuevo parámetro `damp_t`, separado de la restitución normal `damp`, en la copa y en el rotor (`damp_t = 0` equivale a no deslizamiento).
- **Nueva sección "Pruebas para el avance":** equilibrio con $\omega = 0$, perfil tangencial de Couette por bins contra la solución analítica y prueba de flotación (Mahmoudi, 1990). Integrador común `run_phase` con masa por partícula y gravedad propia; kernel `_pair_forces_numba` sin gravedad.
- Se guardan las salidas (gráficas) de las corridas del avance.
