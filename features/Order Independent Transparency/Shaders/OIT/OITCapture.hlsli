#ifndef __OIT_CAPTURE__
#define __OIT_CAPTURE__

#include "OIT/OITCommon.hlsli"

#include "Common/Permutation.hlsli"
#include "Common/SharedData.hlsli"

#if OIT == 1
#	include "OIT/FragmentList.hlsli"
#elif OIT == 3
#	include "OIT/WBOIT.hlsli"
#endif

#if OIT == 3
WBOITResult OIT_CaptureWBOIT(in int2 screenAddress, in float4 color, in float depth)
{
	uint flags = Permutation::ExtraFeatureDescriptor >> OIT_FEATURE_FLAGS_SHIFT;
	uint blend = flags & OIT_FLAGS_BLEND_MODS;
#	if OIT_WRITE_DEPTH
	if (blend == 0u)
		flags |= OIT_FLAGS_DEPTH_WRITE;  // Force enable depth write for alpha Lighting shaders
#	endif
	WBOITResult empty;
	empty.accumAll = 0.0.xxxx;
	empty.revealage = 1.0.xxxx;
	empty.accumFront = 0.0.xxxx;

	const bool skipMult = (blend & OIT_FLAGS_MULTIPLICATIVE) != 0u &&
	                      (SharedData::orderIndependentTransparencySettings.Flags & OIT_SETTINGS_FLAG_CAPTURE_MULTIPLICATIVE) == 0u;
	if (skipMult || (flags & OIT_FLAGS_DISABLED) != 0u)
		return empty;

	[branch] if (SharedData::orderIndependentTransparencySettings.DepthThreshold < 1.0f)
	{
		if (depth > SharedData::orderIndependentTransparencySettings.DepthThreshold)
			return empty;
	}

	return WBOITCapture(color, screenAddress, depth, flags);
}
#else
float4 OIT_Capture(in int2 screenAddress, in float4 color, in float depth)
{
	uint flags = Permutation::ExtraFeatureDescriptor >> OIT_FEATURE_FLAGS_SHIFT;
	uint blend = flags & OIT_FLAGS_BLEND_MODS;
#	if OIT_WRITE_DEPTH
	if (blend == 0u)
		flags |= OIT_FLAGS_DEPTH_WRITE;  // Force enable depth write for alpha Lighting shaders
#	endif
	const bool skipMult = (blend & OIT_FLAGS_MULTIPLICATIVE) != 0u &&
	                      (SharedData::orderIndependentTransparencySettings.Flags & OIT_SETTINGS_FLAG_CAPTURE_MULTIPLICATIVE) == 0u;
	[branch] if (skipMult || (flags & OIT_FLAGS_DISABLED) != 0u)
		return color;

	[branch] if (SharedData::orderIndependentTransparencySettings.DepthThreshold < 1.0f)
	{
		if (depth > SharedData::orderIndependentTransparencySettings.DepthThreshold)
			return color;
	}

	float4 zero = (blend & OIT_FLAGS_MULTIPLICATIVE) != 0u ? float4(1, 1, 1, 1) : float4(0, 0, 0, 0);
	float4 incolor = color;

#	if !OIT_CAPTURE_IGNORE_ALPHA_THRESHOULD
	color.w = max(0.f, color.w - SharedData::orderIndependentTransparencySettings.AlphaThreshold) / (1.f - SharedData::orderIndependentTransparencySettings.AlphaThreshold);
#	endif

	if (blend == OIT_FLAGS_MULTIPLICATIVE_A)
		color = float4(0, 0, 0, (1 - color.w) * color.a);
	else if (blend == OIT_FLAGS_ADDITIVE)
		color = float4(color.xyz * color.w, 0.f);
	else if (blend == OIT_FLAGS_MULTIPLICATIVE)
		color = float4(0, 0, 0, 1 - color.a);
	else
		color = float4(color.xyz * color.w, color.w);

	if (OIT_CaptureImpl(screenAddress, color, depth, flags))
		return zero;
	else
		return incolor;
}
#endif

#endif  // __OIT_CAPTURE__
