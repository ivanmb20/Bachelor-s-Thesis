# Bitácora de versiones — `3d_rheometer/Claude/3d_rheometer.ipynb`

Cada versión del notebook es un commit en la rama `3d-rheometer-work` con una etiqueta (`claude-vN`).
La versión más reciente va arriba. Para ver o recuperar una versión:

```bash
git log --oneline --decorate -- 3d_rheometer/Claude/3d_rheometer.ipynb
git diff claude-v3 claude-v4 -- 3d_rheometer/Claude/3d_rheometer.ipynb
git restore --source=claude-v2 -- 3d_rheometer/Claude/3d_rheometer.ipynb
```

Las claves C1–C10 son las correcciones listadas en la primera celda del notebook.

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
