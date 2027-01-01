#ifndef __WBOIT_RESOLVE__
#define __WBOIT_RESOLVE__

#define OIT_RESOLVE_FUNC WBOITResolve

void WBOITResolve(uint2 pixelAddr, float waterDepth, out float4 ocolor, out float4 wcolor
#if OIT_WRITE_DEPTH
	, out float odepth
#endif
)
{
	float4 accumFront = TexWBOITFrontAccumalation.Load(int3(pixelAddr, 0));
	float4 accumAll = TexWBOITAccumalation.Load(int3(pixelAddr, 0));
	float4 revealageSample = TexWBOITRevealage.Load(int3(pixelAddr, 0));
	float2 revealage = saturate(revealageSample.xy);

	float allAlpha = 1.0 - revealage.x;
	float frontAlpha = 1.0 - revealage.y;
	float3 allColor = accumAll.rgb / (0.000001 + accumAll.a);
	float3 frontColor = accumFront.rgb / (0.000001 + accumFront.a);

	wcolor = float4(allColor * allAlpha, revealage.x);
	ocolor = float4(frontColor * frontAlpha, revealage.y);

#if OIT_WRITE_DEPTH
	odepth = saturate(revealageSample.w);
#endif
}

#endif  // __WBOIT_RESOLVE__
