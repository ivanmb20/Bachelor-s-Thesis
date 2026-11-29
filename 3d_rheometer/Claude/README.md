# `3d_rheometer/Claude/`

Versión del notebook de la tesis modificada con Claude. Sigue el mismo orden de celdas que
`3d_rheometer/3d_rheometer.ipynb` (el notebook original de Iván) y añade correcciones y pruebas documentadas.

| Archivo | Contenido |
| --- | --- |
| `3d_rheometer.ipynb` | Notebook vigente. Cada modificación es un commit nuevo sobre este mismo archivo. |
| `CHANGELOG.md` | Bitácora de versiones: qué cambió en cada una y por qué. |
| `FUNCIONES.md` | Explicación detallada de cada función de la sección *Funciones* y de su construcción. |
| `PROPUESTA_CELDA_PERIODICA.md` | Por qué se necesitan 10 partículas en el gap, por qué el potencial no reduce $N$ y la propuesta de celda periódica. |
| `docs/guia_celda_periodica/GUIA_CELDA_PERIODICA.pdf` | Guía (PDF) del cambio de perspectiva del modelo v4 a la celda periódica, con cada ecuación justificada. Apéndice B: deducción de v_θ y de la torca. Apéndice C: imagen mínima, interacción con las celdas imagen y radio de corte. Fuente LaTeX y figuras en la misma carpeta. |

## Cómo se versiona

- Rama de trabajo: `3d-rheometer-work` (no se toca `main`).
- Un solo archivo de notebook: las versiones anteriores no se guardan como copias (`_respaldo`, `_v2`…), sino en el
  historial de Git. Cada versión lleva una etiqueta `claude-vN`.
- En cada modificación se actualizan juntos el notebook, su entrada en `CHANGELOG.md` y, si cambió alguna
  función, su apartado en `FUNCIONES.md`.

```bash
git log --oneline --decorate -- 3d_rheometer/Claude/3d_rheometer.ipynb   # historial
git diff claude-v3 claude-v4 -- 3d_rheometer/Claude/3d_rheometer.ipynb   # comparar versiones
git restore --source=claude-v1 -- 3d_rheometer/Claude/3d_rheometer.ipynb # recuperar una versión
```

| Etiqueta | Fecha | Resumen |
| --- | --- | --- |
| `claude-v1` | 2026-11-17 | Primera copia modificada: pared externa, `damp_t`, pruebas del avance |
| `claude-v2` | 2026-11-25 | Respaldo: mismo código, salidas borradas |
| `claude-v3` | 2026-11-26 | Plan de experimentos E0–E7, pruebas T0–T1 y correcciones C1–C9 |
| `claude-v4` | 2026-11-26 | Fuerza de Greenspan normalizada (C10) |
| — | 2026-11-27 | Cambios de Iván: prueba de `dz` con factores (1.15, 1.25, 1.35) y corrida de E0 |
| `claude-v5` | 2026-11-27 | Gap de 10 partículas con geometría ISO 3219 y lista de Verlet por celdas (C11) |
| `claude-v6` | 2026-11-27 | Celda periódica del gap con geometría Z3-DIN, 3 296 partículas (C12) |
| — | 2026-11-28 | Cambios de Iván: E2 de 150 000 pasos y `totalSteps = 150000` |
| `claude-v7` | 2026-11-28 | Perfiles radiales de $\rho^*$, $T^*$ y $v_\theta$; vistas de la celda en la simulación larga (C13) |
| `claude-v8` | 2026-11-29 | Paredes de Greenspan con capa de Langevin (no deslizamiento), $\rho^* = 1$, $T^*_w = 0.84$ (C14) |
