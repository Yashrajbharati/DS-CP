param(
    [int]$PageIndex = 0,
    [switch]$Probe
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Runtime.WindowsRuntime

$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($null -eq $engine) { throw 'No Windows OCR recognition language is installed.' }
if ($Probe) { return }

$null = [Windows.Storage.Streams.DataWriter, Windows.Storage.Streams, ContentType=WindowsRuntime]
$null = [Windows.Data.Pdf.PdfDocument, Windows.Data.Pdf, ContentType=WindowsRuntime]
$null = [Windows.Data.Pdf.PdfPageRenderOptions, Windows.Data.Pdf, ContentType=WindowsRuntime]
$null = [Windows.Storage.Streams.InMemoryRandomAccessStream, Windows.Storage.Streams, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]

$methods = [System.WindowsRuntimeSystemExtensions].GetMethods()
$asTask = $methods | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethodDefinition -and
    $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
} | Select-Object -First 1
$asActionTask = $methods | Where-Object {
    $_.Name -eq 'AsTask' -and -not $_.IsGenericMethod -and
    $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncAction'
} | Select-Object -First 1

function Wait-Result($Operation, [Type]$ResultType) {
    $task = $asTask.MakeGenericMethod($ResultType).Invoke($null, @($Operation))
    $task.GetAwaiter().GetResult()
}

$inputStream = [Windows.Storage.Streams.InMemoryRandomAccessStream]::new()
$writer = [Windows.Storage.Streams.DataWriter]::new($inputStream)
try {
    $writer.WriteBytes([Convert]::FromBase64String([Console]::In.ReadToEnd()))
    $null = Wait-Result ($writer.StoreAsync()) ([uint32])
    $null = $writer.DetachStream()
} finally {
    $writer.Dispose()
}
$inputStream.Seek(0)
$document = Wait-Result ([Windows.Data.Pdf.PdfDocument]::LoadFromStreamAsync($inputStream)) ([Windows.Data.Pdf.PdfDocument])
$page = $document.GetPage($PageIndex)
$stream = [Windows.Storage.Streams.InMemoryRandomAccessStream]::new()
try {
    $size = $page.Size
    $scale = [Math]::Min(3, [Math]::Min(2200, [Windows.Media.Ocr.OcrEngine]::MaxImageDimension) / [Math]::Max($size.Width, $size.Height))
    $options = [Windows.Data.Pdf.PdfPageRenderOptions]::new()
    $options.DestinationWidth = [uint32][Math]::Max(1, [Math]::Floor($size.Width * $scale))
    $options.DestinationHeight = [uint32][Math]::Max(1, [Math]::Floor($size.Height * $scale))
    $task = $asActionTask.Invoke($null, @($page.RenderToStreamAsync($stream, $options)))
    $null = $task.GetAwaiter().GetResult()
    $stream.Seek(0)
    $decoder = Wait-Result ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $bitmap = Wait-Result ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime])
    try {
        $result = Wait-Result ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult, Windows.Foundation, ContentType=WindowsRuntime])
        foreach ($line in $result.Lines) { [Console]::WriteLine($line.Text) }
    } finally {
        $bitmap.Dispose()
    }
} finally {
    $stream.Dispose()
    $page.Dispose()
    $inputStream.Dispose()
}
