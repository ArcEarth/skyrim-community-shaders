$ErrorActionPreference = "Stop"

$srcDir = $PSScriptRoot
$outDir = "c:\Users\Yupen\Sources\skyrim-community-shaders\build\cloth-workbench"
$vcpkgInc = "c:\Users\Yupen\Sources\skyrim-community-shaders\build\wt-cloth\build\ALL\vcpkg_installed\x64-windows-static-md-release\include"
$vcvars = "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"

if (-not (Test-Path $vcvars)) {
    throw "vcvars64.bat not found at $vcvars"
}
if (-not (Test-Path $vcpkgInc)) {
    throw "vcpkg include dir not found at $vcpkgInc"
}

New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$cmd = "`"$vcvars`" && cl /nologo /std:c++20 /O2 /EHsc /W3 /MD /I`"$srcDir`" /I`"$vcpkgInc`" /Fo`"$outDir\\`" /Fe`"$outDir\ClothWorkbench.exe`" `"$srcDir\main.cpp`" /link d3d11.lib d3dcompiler.lib windowscodecs.lib ole32.lib user32.lib gdi32.lib"
cmd.exe /c $cmd
if ($LASTEXITCODE -ne 0) {
    throw "Build failed with exit code $LASTEXITCODE"
}

Write-Host "Built: $outDir\ClothWorkbench.exe"
