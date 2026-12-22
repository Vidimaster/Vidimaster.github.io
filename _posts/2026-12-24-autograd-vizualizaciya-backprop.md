---
title: "Визуализация обратного распространения ошибки"
date: 2026-12-24
category: devlog
cover: /assets/img/cover-1.svg
excerpt: "Своя autograd-библиотека с нуля и её «дыхание» на Pygame: как выглядит обучение, если его подсветить."
---

Своя autograd-библиотека с нуля — и отдельная визуализация на Pygame, чтобы увидеть, как сеть учится: каждый градиент подсвечивается по величине, и по вспышкам слоёв видно, где застревает обучение.

<figure class="part">
  <img src="{{ "/assets/img/cover-1.svg" | relative_url }}" alt="График обучения">
  <figcaption>График обучения из демо — тень вместо рамки и золотая линия снизу</figcaption>
</figure>

Ключевая деталь реализации — обратный проход с явным сохранением ссылок на родительские узлы:

```python
def backward(self):
    grads = {self: 1.0}
    for node in reversed(self._topo):
        for parent, local_grad in node.parents:
            grads[parent] = grads.get(parent, 0) + grads[node] * local_grad
    return grads
```

Дальше — план на heat-map весов и запись короткого видео процесса обучения.
