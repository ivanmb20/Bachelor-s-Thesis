# Bitácora de versiones — `3d_rheometer/Claude/3d_rheometer.ipynb`

Cada versión del notebook es un commit en la rama `3d-rheometer-work` con una etiqueta (`claude-vN`).
La versión más reciente va arriba. Para ver o recuperar una versión:

```bash
git log --oneline --decorate -- 3d_rheometer/Claude/3d_rheometer.ipynb
git diff claude-v4 claude-v5 -- 3d_rheometer/Claude/3d_rheometer.ipynb
git restore --source=claude-v2 -- 3d_rheometer/Claude/3d_rheometer.ipynb
```

Las claves C1–C11 son las correcciones listadas en la primera celda del notebook.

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
