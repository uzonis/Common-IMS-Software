param([string]$Compiler = '')
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$nativePath = Join-Path $projectRoot 'native'
$zlibPath = Join-Path $nativePath 'zlib-1.3.1'
$outputPath = Join-Path $projectRoot 'converter/ims_native.dll'
$sources = @((Join-Path $nativePath 'ims_native.c'), (Join-Path $nativePath 'ims_alignment.c'), (Join-Path $nativePath 'ims_spectrum_lod.c'))
foreach ($name in @('adler32', 'crc32', 'inffast', 'inflate', 'inftrees', 'zutil')) {
    $sources += Join-Path $zlibPath "$name.c"
}
if (-not $Compiler) {
    foreach ($candidate in @('gcc', 'clang', 'cl')) {
        $found = Get-Command $candidate -CommandType Application -ErrorAction SilentlyContinue
        if ($found) { $Compiler = $found.Source; break }
    }
}
if (-not $Compiler -or -not (Get-Command $Compiler -CommandType Application -ErrorAction SilentlyContinue)) {
    throw 'C compiler not found. Use a VS Developer PowerShell (clang/cl), MinGW-w64 GCC, or pass -Compiler with its full path.'
}
$compilerName = [System.IO.Path]::GetFileNameWithoutExtension($Compiler).ToLowerInvariant()
if ($compilerName -in @('cl', 'clang-cl')) {
    $buildFolder = Join-Path $projectRoot '.native-build'
    New-Item -ItemType Directory -Force -Path $buildFolder | Out-Null
    & $Compiler /nologo /O2 /fp:strict /std:c11 /LD /DZ_SOLO "/I$zlibPath" @sources "/Fe:$outputPath" "/Fo$buildFolder\\" /link "/IMPLIB:$buildFolder\ims_native.lib" "/PDB:$buildFolder\ims_native.pdb"
} else {
    $flags = @('-std=c99', '-O3', '-ffp-contract=off', '-shared', '-DZ_SOLO', "-I$zlibPath")
    if ($compilerName -like '*gcc*') { $flags += '-static-libgcc' }
    & $Compiler @flags @sources -o $outputPath
}
if ($LASTEXITCODE -ne 0) { throw "Native decoder build failed (exit $LASTEXITCODE)." }
Write-Output "Built $outputPath (bundled zlib 1.3.1)"
