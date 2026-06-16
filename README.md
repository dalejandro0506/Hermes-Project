# Transcriptor de Audio y Video con Diarización de Hablantes

Aplicación de escritorio para Windows que transcribe archivos de audio/video de
forma 100% local usando **Whisper** (vía `faster-whisper`) y separa el texto
por hablante usando **PyAnnote** (diarización), mostrando el resultado como:

```
Speaker 1:
Buenos días a todos.

Speaker 2:
Gracias por la invitación.

Speaker 1:
Empecemos la reunión.
```

Pensada para entrevistas, grupos focales, talleres y reuniones.

---

## 1. Requisitos previos

- **Windows 10/11 de 64 bits**
- **Python 3.11 o superior** → https://www.python.org/downloads/
  - Durante la instalación, marca la casilla **"Add Python to PATH"**.
- **FFmpeg** (necesario para leer mp4, mov, mkv, m4a, aac, etc.)
  1. Descarga el build "release essentials" desde https://www.gyan.dev/ffmpeg/builds/
  2. Descomprime el `.zip`, por ejemplo en `C:\ffmpeg`.
  3. Agrega `C:\ffmpeg\bin` a la variable de entorno `PATH`.
  4. Verifica con: `ffmpeg -version` en una nueva ventana de CMD.
- (Opcional, recomendado para velocidad) **GPU NVIDIA con CUDA** y los
  drivers actualizados. La aplicación detecta automáticamente si hay GPU
  disponible; si no, usa CPU.

---

## 2. Crear entorno virtual e instalar dependencias

Abre una terminal (CMD o PowerShell) dentro de la carpeta `app/`:

```bat
cd app
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
```

### 2.1 Instalación solo CPU

```bat
pip install -r requirements.txt
```

### 2.2 Instalación con soporte GPU/CUDA (recomendado si tienes NVIDIA)

Instala primero la build de PyTorch con CUDA (ajusta `cu121` según tu
versión de CUDA; consulta https://pytorch.org/get-started/locally/):

```bat
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

`faster-whisper` y `pyannote.audio` usarán automáticamente la GPU si
`torch.cuda.is_available()` devuelve `True`. La interfaz muestra el
dispositivo detectado ("Dispositivo detectado: CUDA" o "CPU").

---

## 3. Configurar el token de Hugging Face (necesario para diarización)

La diarización usa el modelo `pyannote/speaker-diarization-3.1`, que requiere
un token de Hugging Face y aceptar sus condiciones de uso:

1. Crea una cuenta gratuita en https://huggingface.co/join
2. Acepta las condiciones de los modelos:
   - https://huggingface.co/pyannote/speaker-diarization-3.1
   - https://huggingface.co/pyannote/segmentation-3.0
3. Genera un token (rol "Read") en https://huggingface.co/settings/tokens
4. Abre `app/config.json` y pega el token:

```json
{
  "whisper_model": "large-v3",
  "huggingface_token": "hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
}
```

> Si no configuras el token, la aplicación seguirá funcionando: transcribirá
> el audio normalmente pero asignará todo el texto a un único hablante
> ("Speaker 1"), ya que la diarización quedará deshabilitada.

---

## 4. Ejecutar la aplicación

```bat
cd app
venv\Scripts\activate
python main.py
```

### Crear un acceso directo para abrir con un doble clic

Una vez creado el entorno virtual (paso 2) e instaladas las dependencias,
puedes generar un acceso directo en el Escritorio para abrir la aplicación
sin usar la terminal:

1. Ve a la carpeta `app/`.
2. Haz **doble clic** en `Crear acceso directo en el Escritorio.vbs`.
3. Aparecerá un mensaje confirmando que se creó el acceso directo
   **"Transcriptor"** en tu Escritorio.
4. A partir de ahora, haz doble clic en ese ícono para abrir la aplicación
   (sin ventana de consola).

Este paso solo se hace **una vez**. Si necesitas ver mensajes de error
durante la ejecución (por ejemplo, para depurar un problema), usa en su
lugar `Iniciar_Transcriptor.bat`, que abre la aplicación mostrando la
consola.

### Uso

1. **Seleccionar archivo**: elige un archivo `mp3, wav, m4a, mp4, aac, flac,
   ogg, mov, mkv`.
2. **Modelo Whisper**: elige `tiny`, `base`, `small`, `medium` o `large-v3`
   (por defecto `large-v3`, el más preciso pero más lento).
3. Pulsa **Transcribir**. La barra de progreso y la etiqueta de estado
   mostrarán: *Cargando modelo... → Diarizando... → Transcribiendo... →
   Generando salida... → Finalizado.*
4. El resultado aparece en el área de texto, agrupado por hablante.
5. Usa **Exportar TXT / DOCX / XLSX** para guardar el resultado.

Los logs de ejecución se guardan en `app/logs/app.log` (útil para
diagnosticar errores).

---

## 5. Formatos de exportación

- **TXT**: texto plano con el formato `Speaker N:` seguido del texto, igual
  que se muestra en pantalla.
- **DOCX**: documento de Word con el nombre del hablante en negrita y un
  párrafo por intervención.
- **XLSX**: hoja de cálculo con columnas `Start`, `End`, `Speaker`, `Text`
  (tiempos en formato `HH:MM:SS`).

---

## 6. Empaquetado como ejecutable (Transcriptor.exe)

Debido al gran tamaño de las dependencias de PyTorch/Whisper/PyAnnote, se
recomienda usar **PyInstaller en modo `--onedir`** (carpeta), que es más
fiable y rápido de iniciar que `--onefile`. Ambas opciones se describen a
continuación.

### 6.1 Instalar PyInstaller

```bat
venv\Scripts\activate
pip install pyinstaller
```

### 6.2 Opción recomendada: `--onedir` (carpeta de distribución)

```bat
pyinstaller --noconfirm --windowed --name Transcriptor ^
  --collect-all customtkinter ^
  --collect-all faster_whisper ^
  --collect-all pyannote ^
  --collect-all torch ^
  --collect-all torchaudio ^
  --add-data "config.json;." ^
  main.py
```

El resultado queda en `dist\Transcriptor\Transcriptor.exe`. Distribuye toda
la carpeta `dist\Transcriptor` (no solo el `.exe`), ya que contiene las
librerías y modelos necesarios. Copia `config.json` junto al ejecutable si
no se incluyó automáticamente.

### 6.3 Alternativa: `--onefile`

```bat
pyinstaller --noconfirm --onefile --windowed --name Transcriptor ^
  --collect-all customtkinter ^
  --collect-all faster_whisper ^
  --collect-all pyannote ^
  --collect-all torch ^
  --collect-all torchaudio ^
  --add-data "config.json;." ^
  main.py
```

Genera un único `dist\Transcriptor.exe`. El arranque es más lento (debe
descomprimirse en un directorio temporal cada vez) y el archivo puede ser muy
pesado (varios GB) por el tamaño de PyTorch.

### 6.4 Notas importantes sobre el empaquetado

- Los **modelos de Whisper y PyAnnote se descargan la primera vez que se
  usan** y se guardan en la caché de Hugging Face del usuario
  (`%USERPROFILE%\.cache\huggingface`). El `.exe` no los incluye; el
  ordenador donde se ejecute necesitará conexión a internet la primera vez
  para descargarlos (después funcionan sin conexión).
- Asegúrate de que **FFmpeg esté instalado y en el `PATH`** del equipo donde
  se ejecute el `.exe`.
- `config.json` debe quedar **junto al ejecutable** (editable) para poder
  cambiar el modelo por defecto o el token de Hugging Face sin recompilar.

---

## 7. Estructura del proyecto

```
app/
│
├── main.py                  # Punto de entrada
├── pipeline.py              # Orquesta transcripción + diarización + alineación
├── config.json              # Configuración (modelo Whisper, token HF)
├── requirements.txt
├── README.md
│
├── gui/
│   ├── __init__.py
│   └── window.py             # Interfaz CustomTkinter
│
├── transcription/
│   ├── __init__.py
│   └── whisper_engine.py      # Motor Whisper local (faster-whisper)
│
├── diarization/
│   ├── __init__.py
│   └── speaker_engine.py      # Motor de diarización PyAnnote
│
├── export/
│   ├── __init__.py
│   ├── txt_export.py
│   ├── docx_export.py
│   └── excel_export.py
│
├── utils/
│   ├── __init__.py
│   ├── time_utils.py          # Conversión de segundos <-> HH:MM:SS
│   ├── logger.py               # Configuración de logging
│   └── config_manager.py       # Carga/guardado de config.json
│
└── logs/
    └── app.log                 # Generado automáticamente
```

---

## 8. Solución de problemas

| Problema | Causa probable | Solución |
|---|---|---|
| "No se pudo cargar el pipeline de diarización" | Token de Hugging Face vacío/incorrecto, o no se aceptaron las condiciones de los modelos | Revisa el paso 3 |
| El audio mp4/m4a/mov no carga | FFmpeg no está instalado o no está en el `PATH` | Revisa el paso 1 |
| Todo aparece como "Speaker 1" | Diarización deshabilitada (sin token) o un solo hablante detectado | Configura el token de Hugging Face |
| Transcripción muy lenta | Modelo `large-v3` en CPU | Usa un modelo más pequeño (`small`, `medium`) o instala soporte CUDA |
| La interfaz se congela | No debería ocurrir: el procesamiento corre en un hilo aparte. Si ocurre, revisa `logs/app.log` | Reporta el error con el log |

---

## 9. Funcionalidades futuras (arquitectura preparada)

El proyecto está organizado para añadir fácilmente:

- **Resumen automático de entrevistas** y **extracción de temas**: se puede
  agregar un módulo `analysis/` que reciba la lista de `AlignedSegment` de
  `pipeline.py` y use un modelo local (p. ej. vía `transformers`) o una API.
- **Exportación a PDF**: agregar `export/pdf_export.py` siguiendo el mismo
  patrón que `txt_export.py` / `docx_export.py` (recibe `List[AlignedSegment]`
  y una ruta de salida).
- **Traducción automática**: agregar un paso opcional entre la transcripción
  y la alineación que traduzca `TranscriptSegment.text` (p. ej. con un modelo
  local de traducción).
- **Identificación manual de participantes**: como los segmentos exportados
  usan etiquetas simples (`Speaker 1`, `Speaker 2`, ...), basta con un
  diccionario de reemplazo (`{"Speaker 1": "Entrevistador"}`) aplicado antes
  de renderizar/exportar, o un panel en la GUI que permita renombrar
  hablantes antes de exportar.

Estas extensiones pueden añadirse sin modificar `whisper_engine.py` ni
`speaker_engine.py`, ya que `pipeline.py` actúa como punto único de
integración entre los motores y la interfaz/exportación.
