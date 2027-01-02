$ErrorActionPreference = "Stop"

$srcDir = $PSScriptRoot
$repoRoot = (Resolve-Path "$srcDir\..\..").Path
$outDir = "c:\Users\Yupen\Sources\skyrim-community-shaders\build\cloth-workbench"
$vcpkgCandidates = @(
    "c:\Users\Yupen\Sources\skyrim-community-shaders\build\org-cloth-all\vcpkg_installed\x64-windows-static-md-release\include",
    "$repoRoot\build\ALL\vcpkg_installed\x64-windows-static-md-release\include",
    "c:\Users\Yupen\Sources\skyrim-community-shaders\build\wt-cloth\build\ALL\vcpkg_installed\x64-windows-static-md-release\include"
)
$vcpkgInc = $vcpkgCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
$vcvars = "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat"

if (-not (Test-Path $vcvars)) {
    throw "vcvars64.bat not found at $vcvars"
}
if (-not $vcpkgInc) {
    throw "vcpkg include dir not found in any candidate path: $($vcpkgCandidates -join ', ')"
}

New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$cmd = "`"$vcvars`" && cl /nologo /std:c++20 /O2 /EHsc /W3 /MD /I`"$srcDir`" /I`"$vcpkgInc`" /Fo`"$outDir\\`" /Fe`"$outDir\ClothWorkbench.exe`" `"$srcDir\main.cpp`" /link d3d11.lib d3dcompiler.lib windowscodecs.lib ole32.lib user32.lib gdi32.lib"
cmd.exe /c $cmd
if ($LASTEXITCODE -ne 0) {
    throw "Build failed with exit code $LASTEXITCODE"
}

Write-Host "Built: $outDir\ClothWorkbench.exe"
