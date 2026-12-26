# Cómo contribuir a AgentFlow

¡Gracias por querer ayudar! AgentFlow es un proyecto open source pensado para principiantes, así que valoramos mucho las explicaciones claras.

## Pasos

1. Haz un fork del repositorio: https://github.com/ghost-2424/agentflow
2. Crea una rama para tu cambio: `git checkout -b mi-mejora`
3. Haz tus cambios. **No añadas dependencias externas**: AgentFlow usa solo la biblioteca estándar de Python.
4. Ejecuta las pruebas:

   ```bash
   python3 -m unittest discover -s tests -v
   python3 -m agentflow demo
   ```

5. Si cambias la web (`docs/index.html`), ábrela en el navegador y revisa que se vea bien en PC, tablet y teléfono.
6. Abre un Pull Request explicando qué cambiaste y por qué.

## Ideas para contribuir

- Nuevas herramientas integradas en `agentflow/core.py`.
- Más flujos de ejemplo en `examples/`.
- Mejores mensajes de error en español.
- Traducciones de la documentación.

## Estilo

- Código sencillo y comentado cuando ayude a entender.
- Mensajes para el usuario en español.
- Cada cambio importante debe incluir una prueba.

Al contribuir aceptas que tu aporte se publique bajo la licencia MIT.
