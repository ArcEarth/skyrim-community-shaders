#ifndef DXAOITRESOLVE_H
#define DXAOITRESOLVE_H

#include "OIT/DXAOIT.hlsli"
#include "OIT/FragmentList.hlsli"

#if defined(OIT_DEBUG)
#	define OIT_RESOLVE_FUNC AOITDebug
#else
#	define OIT_RESOLVE_FUNC AOITResolve
#endif

void AOITDebug(uint2 screenAddress, float waterDepth, out float4 ocolor, out float4 owcolor
#if OIT_WRITE_DEPTH
	, out float odepth
#endif
)
{
#if OIT_WRITE_DEPTH
	odepth = 1.0;
#endif

	static const float3 colors[8] = {
		float3(0.1, 0.1, 1.0),
		float3(0.1, 0.4, 0.8),
		float3(0.1, 0.8, 0.4),
		float3(0.1, 1.0, 0.1),
		float3(0.5, 0.5, 0.1),
		float3(0.8, 0.4, 0.1),
		float3(1.0, 0.1, 0.1),
		float3(0.8, 0.1, 0.8),
	};

	FragmentListNode node;
	uint firstNodeOffset = FL_GetFirstNodeOffset(screenAddress);
	int count = 0;
	[loop] for (uint nodeOffset = firstNodeOffset; nodeOffset != 0u; nodeOffset = node.next)
	{
		node = FL_GetNode(nodeOffset);

		float depth;
		uint flags;
		FL_UnpackDepthAndFlags(node.packedDepthAndFlags, depth, flags);
#if OIT_WRITE_DEPTH
		if ((flags & OIT_FLAGS_DEPTH_WRITE) != 0u)
			odepth = min(odepth, depth);
#endif
		count++;
	}
	count = min(count, 8);
	// Avoid dynamic indexing into static array (AMD scratch penalty).
	float3 heat = 0.0.xxx;
	[unroll] for (int k = 0; k < 8; ++k)
	{
		if (count == (k + 1))
			heat = colors[k];
	}
	ocolor = count > 0 ? float4(heat, 1.0) : float4(0.0, 0.0, 0.0, 1.0);
	owcolor = ocolor;
}

void AOITResolve(uint2 screenAddress, float waterDepth, out float4 ocolor, out float4 owcolor
#if OIT_WRITE_DEPTH
	, out float odepth
#endif
)
{
	uint i;
	uint nodeOffset;

	uint firstNodeOffset = FL_GetFirstNodeOffset(screenAddress);
#if OIT_WRITE_DEPTH
	odepth = 1.0;
#endif

	FragmentListNode node;
	AOITData data;
	[unroll] for (i = 0; i < OIT_RT_COUNT; ++i)
	{
		data.depth[i] = OIT_EMPTY_NODE_DEPTH.xxxx;
		data.trans[i] = OIT_FIRST_NODE_TRANS.xxxx;
	}

	bool water = false;
	[loop] for (nodeOffset = firstNodeOffset; nodeOffset != 0u; nodeOffset = node.next)
	{
		node = FL_GetNode(nodeOffset);

		float depth;
		uint flags;
		FL_UnpackDepthAndFlags(node.packedDepthAndFlags, depth, flags);
		float4 nodeColor = FL_UnpackColor(node.packedColorRGBA);

		[flatten] if (depth > waterDepth)
			water = true;

		// Additive blend does not affect visibility function.
		if (nodeColor.w >= 0.00392156863f) {
			float vis = saturate(1.0 - nodeColor.w);
			AOITInsertFragment(depth, vis, data);
		}
	}

	float3 color = 0.0.xxx;
	float3 wcolor = 0.0.xxx;

	[loop] for (nodeOffset = firstNodeOffset; nodeOffset != 0u; nodeOffset = node.next)
	{
		node = FL_GetNode(nodeOffset);

		float depth;
		uint flags;
		FL_UnpackDepthAndFlags(node.packedDepthAndFlags, depth, flags);
#if OIT_WRITE_DEPTH
		if ((flags & OIT_FLAGS_DEPTH_WRITE) != 0u)
			odepth = min(odepth, depth);
#endif

		float4 nodeColor = FL_UnpackColor(node.packedColorRGBA);
		AOITFragment frag = AOITFindFragment(data, depth);
		float vis = frag.index == 0 ? 1.0f : frag.transA;
		float3 visColor = nodeColor.xyz * vis.xxx;

		wcolor += visColor;
		[flatten] if (depth <= waterDepth)
			color += visColor;
	}

	float wtrans = data.trans[OIT_RT_COUNT - 1][3];
	float trans;
	if (!water) {
		trans = wtrans;
	} else {
		AOITFragment wfrag = AOITFindFragment(data, waterDepth);
		trans = wfrag.index == 0 ? 1.0 : wfrag.transA;
	}

	ocolor = float4(color, trans);
	owcolor = float4(wcolor, wtrans);
}

#endif  // DXAOITRESOLVE_H
