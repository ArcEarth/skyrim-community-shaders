#if !defined(OIT_WRITE_DEPTH)
#	define OIT_WRITE_DEPTH 0
#endif

#define OIT_RESOLVE 1

#include "Common/OrgResources.hlsli"

struct OitResolvePush
{
	uint RenderWidth;
	uint Pad0;
	uint Pad1;
	uint Pad2;
};

#if defined(OIT_BLENDED)
#	define OIT_RESOLVE_RESOURCES(X)                        \
		X(SRV, Texture2D<float>, TexWaterDepth, 0)          \
		X(SRV, Texture2D<float4>, TexWBOITFrontAccumalation, 1) \
		X(SRV, Texture2D<float4>, TexWBOITAccumalation, 2)  \
		X(SRV, Texture2D<float4>, TexWBOITRevealage, 3)     \
		X(PUSH, OitResolvePush, OitResolveParams, 0)
#else
#	define OIT_RESOLVE_RESOURCES(X)                         \
		X(SRV, Texture2D<float>, TexWaterDepth, 0)           \
		X(SRV, StructuredBuffer<uint>, OitHeaderBuffer, 1)   \
		X(SRV, StructuredBuffer<uint4>, OitNodesBuffer, 2)   \
		X(PUSH, OitResolvePush, OitResolveParams, 0)
#endif
ORG_PUSH_BLOCK(OIT_RESOLVE_RESOURCES(ORG_HANDLE))
OIT_RESOLVE_RESOURCES(ORG_RESOURCE)

#include "OIT/OITCommon.hlsli"

#if defined(OIT_BLENDED)
#	include "OIT/WBOITResolve.hlsli"
#else
#	include "OIT/DXAOITResolve.hlsli"
#endif

struct VS_OUTPUT
{
	float4 Position: SV_POSITION;
	float2 TexCoord: TEXCOORD0;
};

struct PS_OUT
{
	float4 Color: SV_Target0;
	float4 Alpha: SV_Target1;
#if OIT_WRITE_DEPTH
	float AlphaDepth: SV_Target2;
	float Depth: SV_Depth;
#endif
};

PS_OUT main(VS_OUTPUT input)
{
	PS_OUT psout;
	const uint2 address = uint2(input.Position.xy);
	float waterDepth = TexWaterDepth.Load(int3(address, 0));
	waterDepth = waterDepth > 0.0 ? waterDepth : 1.0;

	float4 color;
	float4 wcolor;
#if OIT_WRITE_DEPTH
	float odepth = 1.0;
	OIT_RESOLVE_FUNC(address, waterDepth, color, wcolor, odepth);
#else
	OIT_RESOLVE_FUNC(address, waterDepth, color, wcolor);
#endif

	color.w = 1.0 - color.w;
	wcolor.w = 1.0 - wcolor.w;
	if (wcolor.w > 0.f)
		wcolor.xyz /= wcolor.w;

	psout.Color = color;
	psout.Alpha = wcolor;
#if OIT_WRITE_DEPTH
	psout.AlphaDepth = wcolor.w > 0.0 && odepth < 1.0 ? 1.0 - odepth : 0.0;
	psout.Depth = min(odepth, waterDepth);
#endif
	return psout;
}
