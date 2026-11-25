# Bitácora de versiones — `3d_rheometer/Claude/3d_rheometer.ipynb`

Cada versión del notebook es un commit en la rama `3d-rheometer-work` con una etiqueta (`claude-vN`).
La versión más reciente va arriba. Para ver o recuperar una versión:

```bash
git log --oneline --decorate -- 3d_rheometer/Claude/3d_rheometer.ipynb
git diff claude-v3 claude-v4 -- 3d_rheometer/Claude/3d_rheometer.ipynb
git restore --source=claude-v2 -- 3d_rheometer/Claude/3d_rheometer.ipynb
```

Las claves C1–C10 son las correcciones listadas en la primera celda del notebook.

## claude-v2 — 2026-11-25 · Respaldo previo al plan de experimentos
Archivo de origen: `3d_rheometer_respaldo_2026-11-25.ipynb`.

- **Código idéntico a claude-v1.** Solo cambian las salidas guardadas: se borraron las gráficas de las pruebas de equilibrio y de Couette. Es el punto de partida limpio antes de reestructurar el notebook.

## claude-v1 — 2026-11-17 · Primera copia modificada por Claude
Archivo de origen: `3d_rheometer_claude.ipynb`. Base: `3d_rheometer/3d_rheometer.ipynb` (commit `413b4a5`).

- **Pared externa (antecedente de C3):** en `keepInside` se saca la raíz de `r_xy` (que guarda $r^2$) antes de reflejar en $r = R_{out}$. Antes las partículas reflejadas salían disparadas e inyectaban energía.
- **Restitución tangencial (antecedente de C4):** nuevo parámetro `damp_t`, separado de la restitución normal `damp`, en la copa y en el rotor (`damp_t = 0` equivale a no deslizamiento).
- **Nueva sección "Pruebas para el avance":** equilibrio con $\omega = 0$, perfil tangencial de Couette por bins contra la solución analítica y prueba de flotación (Mahmoudi, 1990). Integrador común `run_phase` con masa por partícula y gravedad propia; kernel `_pair_forces_numba` sin gravedad.
- Se guardan las salidas (gráficas) de las corridas del avance.
