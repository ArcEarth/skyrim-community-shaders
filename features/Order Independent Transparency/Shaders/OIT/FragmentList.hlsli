/////////////////////////////////////////////////////////////////////////////////////////////
// Copyright 2017 Intel Corporation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
/////////////////////////////////////////////////////////////////////////////////////////////

#ifndef H_FRAGMENT_LIST
#define H_FRAGMENT_LIST

#include "OIT/OITCommon.hlsli"

//////////////////////////////////////////////
// Structs
//////////////////////////////////////////////

struct FragmentListNode
{
	uint next;
	float packedDepthAndFlags;
	uint2 packedColorRGBA;
};

#if !defined(OIT_RESOLVE)
#	include "Common/DeviceRef.hlsli"
#endif

//////////////////////////////////////////////
// Helper Functions
//////////////////////////////////////////////

static const float FL_HALF_MAX = 65504.0;

float FL_PackDepthAndFlags(in float depth, in uint flags)
{
	float packedDepth = saturate(1.0 - depth);
	return (flags & OIT_FLAGS_DEPTH_WRITE) ? -packedDepth : packedDepth;
}

void FL_UnpackDepthAndFlags(in float packedDepthAndFlags, out float depth, out uint flags)
{
	depth = 1.0 - abs(packedDepthAndFlags);
	flags = packedDepthAndFlags < 0 ? OIT_FLAGS_DEPTH_WRITE : 0;
}

uint FL_PackHalf2(in float2 unpackedInput)
{
	uint2 packed = f32tof16(clamp(unpackedInput, 0.0.xx, FL_HALF_MAX.xx));
	return packed.x | (packed.y << 16UL);
}

float2 FL_UnpackHalf2(in uint packedInput)
{
	return f16tof32(uint2(packedInput & 0xFFFFUL, packedInput >> 16UL));
}

uint2 FL_PackColor(in float4 unpackedInput)
{
	float4 clampedColor = clamp(unpackedInput, 0.0.xxxx, FL_HALF_MAX.xxxx);
	return uint2(FL_PackHalf2(clampedColor.xy), FL_PackHalf2(clampedColor.zw));
}

float4 FL_UnpackColor(in uint2 packedColorRGBA)
{
	return float4(FL_UnpackHalf2(packedColorRGBA.x), FL_UnpackHalf2(packedColorRGBA.y));
}

#if defined(OIT_RESOLVE)

uint FL_GetFirstNodeOffset(uint2 screenAddress)
{
	return OitHeaderBuffer[screenAddress.y * OitResolveParams.RenderWidth + screenAddress.x];
}

FragmentListNode FL_GetNode(uint nodeAddress)
{
	const uint4 raw = OitNodesBuffer[nodeAddress];
	FragmentListNode node;
	node.next = raw.x;
	node.packedDepthAndFlags = asfloat(raw.y);
	node.packedColorRGBA = raw.zw;
	return node;
}

#else

bool OIT_CaptureImpl(in int2 screenAddress, in float4 color, in float depth, uint flags)
{
	// Skip helper lanes before any UAV atomic write (GCN helper-lane hang prevention).
	if (IsHelperLane())
		return true;

	const uint2 packedColor = FL_PackColor(color);
	// Discard fully transparent black pixels.
	if ((packedColor.x | packedColor.y) == 0u)
		return true;

	const uint headerSlot = SharedData::orderIndependentTransparencySettings.HeaderRefSlot;
	const uint nodesSlot = SharedData::orderIndependentTransparencySettings.NodesRefSlot;
	const uint renderWidth = SharedData::orderIndependentTransparencySettings.RenderWidth;
	const uint maxNodes = SharedData::orderIndependentTransparencySettings.MaxListNodes;
	if (min(min(headerSlot, nodesSlot), renderWidth) == 0u || maxNodes <= 4u)
		return false;

	RWByteAddressBuffer headerBuf = DeviceRefUniformRWBuffer(uint2(headerSlot, 0u));
	RWByteAddressBuffer nodesBuf = DeviceRefUniformRWBuffer(uint2(nodesSlot, 0u));

	// Reserve slots 0..3 (64-byte cache line) for the atomic node allocator at byte 0.
	uint prevCount = 0u;
	nodesBuf.InterlockedAdd(0u, 1u, prevCount);
	if (prevCount >= (maxNodes - 4u))
		return false;

	const uint newNodeAddress = prevCount + 4u;
	const uint headerOffset = (uint(screenAddress.y) * renderWidth + uint(screenAddress.x)) * 4u;
	uint oldNodeAddress = 0u;
	headerBuf.InterlockedExchange(headerOffset, newNodeAddress, oldNodeAddress);

	const float packedDepthAndFlags = FL_PackDepthAndFlags(depth, flags);
	nodesBuf.Store4(newNodeAddress * 16u, uint4(oldNodeAddress, asuint(packedDepthAndFlags), packedColor.x, packedColor.y));
	return true;
}

#endif  // OIT_RESOLVE

#endif  // H_FRAGMENT_LIST
