$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$exe = "c:\Users\Yupen\Sources\skyrim-community-shaders\build\cloth-workbench\ClothWorkbench.exe"
if (-not (Test-Path $exe)) {
    & (Join-Path $PSScriptRoot "build.ps1")
}

$nif = "C:\Program Files (x86)\Steam\steamapps\common\Skyrim Special Edition\ModOrganizer\mods\Cosplay Pack Gala - hdt SMP (CBBE 3BA)\Meshes\Caenarvon\Cosplay\Gala_DressI_1.nif"
$skel = "C:\Program Files (x86)\Steam\steamapps\common\Skyrim Special Edition\ModOrganizer\mods\XP32 Maximum Skeleton Special Extended\meshes\actors\character\character assets female\skeleton_female.nif"
$xml = "C:\Program Files (x86)\Steam\steamapps\common\Skyrim Special Edition\ModOrganizer\mods\Cosplay Pack Gala - hdt SMP (CBBE 3BA)\Meshes\Caenarvon\Cosplay\XML\GLDressI.xml"
$mask = Join-Path $repoRoot "features\Cloth Simulation\ClothSimulation\Masks\Buckingham_10_dress_mask.png"
$matJson = Join-Path $repoRoot "features\Cloth Simulation\ClothSimulation\Equipment\BuckinghamDress.json"

$cliArgs = @(
    "view",
    "--nif", $nif,
    "--shape", "10_dress",
    "--body-shape", "3BA",
    "--rigid-shapes", "10_dress_neck,10_dress_sash,10_dress_strap",
    "--skeleton", $skel,
    "--xml", $xml,
    "--mask", $mask,
    "--material", $matJson,
    "--pin-mode", "mask",
    "--layer-mode", "auto",
    "--scenario", "walk",
    "--view-mode", "crumple"
) + $args

& $exe @cliArgs
exit $LASTEXITCODE
