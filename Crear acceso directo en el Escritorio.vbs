' Crea un acceso directo "Transcriptor" en el Escritorio que abre la
' aplicacion directamente (sin ventana de consola), usando el Python
' del entorno virtual "venv" creado segun el README.md.
'
' Uso: doble clic sobre este archivo. Solo es necesario hacerlo una vez.

Set fso = CreateObject("Scripting.FileSystemObject")
Set oWS = CreateObject("WScript.Shell")

appDir = fso.GetParentFolderName(WScript.ScriptFullName)
pythonwPath = appDir & "\venv\Scripts\pythonw.exe"

If Not fso.FileExists(pythonwPath) Then
    MsgBox "No se encontro el entorno virtual (carpeta 'venv')." & vbCrLf & vbCrLf & _
           "Primero sigue los pasos 1 y 2 del README.md para crear el " & _
           "entorno virtual e instalar las dependencias, y luego ejecuta " & _
           "este archivo de nuevo.", 48, "Transcriptor - Entorno no encontrado"
    WScript.Quit
End If

desktopDir = oWS.SpecialFolders("Desktop")
shortcutPath = desktopDir & "\Transcriptor.lnk"

Set oLink = oWS.CreateShortcut(shortcutPath)
oLink.TargetPath = pythonwPath
oLink.Arguments = "main.py"
oLink.WorkingDirectory = appDir
oLink.IconLocation = pythonwPath & ",0"
oLink.Description = "Transcriptor de Audio y Video con diarizacion de hablantes"
oLink.Save

MsgBox "Listo. Se creo el acceso directo 'Transcriptor' en el Escritorio." & vbCrLf & _
       "Haz doble clic en el para abrir la aplicacion.", 64, "Transcriptor"
