' Inicia Hermes directamente (sin ventana de consola), usando el Python del
' entorno virtual creado segun el README.md.
'
' Uso: doble clic sobre este archivo para abrir la aplicacion.

Set fso = CreateObject("Scripting.FileSystemObject")
Set oWS = CreateObject("WScript.Shell")

appDir = fso.GetParentFolderName(WScript.ScriptFullName)

' Busca pythonw.exe primero en 'venv' y, si no, en '.venv'.
pythonwPath = appDir & "\venv\Scripts\pythonw.exe"
If Not fso.FileExists(pythonwPath) Then
    pythonwPath = appDir & "\.venv\Scripts\pythonw.exe"
End If

If Not fso.FileExists(pythonwPath) Then
    MsgBox "No se encontro el entorno virtual (carpeta 'venv' o '.venv')." & vbCrLf & vbCrLf & _
           "Primero sigue los pasos del README.md para crear el entorno virtual " & _
           "e instalar las dependencias, y luego ejecuta este archivo de nuevo.", _
           48, "Hermes - Entorno no encontrado"
    WScript.Quit
End If

' Lanza la aplicacion sin consola (estilo de ventana 0 = oculta).
oWS.CurrentDirectory = appDir
oWS.Run """" & pythonwPath & """ """ & appDir & "\main.py""", 0, False
