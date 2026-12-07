# Robust icon fix

Иконка переведена на новые уникальные resource names:

- `@mipmap/standoff_cv_icon`
- `@mipmap/standoff_cv_icon_round`

Это сделано специально, чтобы старые файлы `ic_launcher_foreground.xml` / `ic_launcher.xml`, если они остались в старой папке проекта после распаковки поверх, больше не влияли на иконку.

Manifest теперь использует:

```xml
android:icon="@mipmap/standoff_cv_icon"
android:roundIcon="@mipmap/standoff_cv_icon_round"
```

Если лаунчер всё ещё показывает старую иконку, нужно удалить старое приложение и поставить заново или очистить cache лаунчера.
