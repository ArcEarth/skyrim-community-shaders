#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace Nif
{
	struct float2
	{
		float x = 0.0f;
		float y = 0.0f;
	};

	struct float3
	{
		float x = 0.0f;
		float y = 0.0f;
		float z = 0.0f;
	};

	struct float4
	{
		float x = 0.0f;
		float y = 0.0f;
		float z = 0.0f;
		float w = 0.0f;
	};

	struct Transform
	{
		float rotate[3][3]{
			{ 1.0f, 0.0f, 0.0f },
			{ 0.0f, 1.0f, 0.0f },
			{ 0.0f, 0.0f, 1.0f }
		};
		float3 translate{ 0.0f, 0.0f, 0.0f };
		float scale = 1.0f;

		Transform Invert() const
		{
			Transform ret{};
			for (int r = 0; r < 3; ++r)
				for (int c = 0; c < 3; ++c)
					ret.rotate[r][c] = rotate[c][r];
			ret.scale = (std::abs(scale) > 1e-8f) ? (1.0f / scale) : 1.0f;
			float3 negT{ -translate.x, -translate.y, -translate.z };
			float3 rNegT{
				ret.rotate[0][0] * negT.x + ret.rotate[0][1] * negT.y + ret.rotate[0][2] * negT.z,
				ret.rotate[1][0] * negT.x + ret.rotate[1][1] * negT.y + ret.rotate[1][2] * negT.z,
				ret.rotate[2][0] * negT.x + ret.rotate[2][1] * negT.y + ret.rotate[2][2] * negT.z
			};
			ret.translate = { rNegT.x * ret.scale, rNegT.y * ret.scale, rNegT.z * ret.scale };
			return ret;
		}

		Transform operator*(const Transform& rhs) const
		{
			Transform ret{};
			ret.scale = scale * rhs.scale;
			for (int r = 0; r < 3; ++r) {
				for (int c = 0; c < 3; ++c) {
					ret.rotate[r][c] =
						rotate[r][0] * rhs.rotate[0][c] +
						rotate[r][1] * rhs.rotate[1][c] +
						rotate[r][2] * rhs.rotate[2][c];
				}
			}
			float3 rT{
				rotate[0][0] * rhs.translate.x + rotate[0][1] * rhs.translate.y + rotate[0][2] * rhs.translate.z,
				rotate[1][0] * rhs.translate.x + rotate[1][1] * rhs.translate.y + rotate[1][2] * rhs.translate.z,
				rotate[2][0] * rhs.translate.x + rotate[2][1] * rhs.translate.y + rotate[2][2] * rhs.translate.z
			};
			ret.translate = {
				translate.x + rT.x * scale,
				translate.y + rT.y * scale,
				translate.z + rT.z * scale
			};
			return ret;
		}

		float3 operator*(const float3& p) const
		{
			return {
				(rotate[0][0] * p.x + rotate[0][1] * p.y + rotate[0][2] * p.z) * scale + translate.x,
				(rotate[1][0] * p.x + rotate[1][1] * p.y + rotate[1][2] * p.z) * scale + translate.y,
				(rotate[2][0] * p.x + rotate[2][1] * p.y + rotate[2][2] * p.z) * scale + translate.z
			};
		}

		float3 RotateVector(const float3& p) const
		{
			return {
				rotate[0][0] * p.x + rotate[0][1] * p.y + rotate[0][2] * p.z,
				rotate[1][0] * p.x + rotate[1][1] * p.y + rotate[1][2] * p.z,
				rotate[2][0] * p.x + rotate[2][1] * p.y + rotate[2][2] * p.z
			};
		}
	};

	enum VertexAttribute : uint8_t
	{
		VA_POSITION = 0x0,
		VA_TEXCOORD0 = 0x1,
		VA_TEXCOORD1 = 0x2,
		VA_NORMAL = 0x3,
		VA_BINORMAL = 0x4,
		VA_COLOR = 0x5,
		VA_SKINNING = 0x6,
		VA_LANDDATA = 0x7,
		VA_EYEDATA = 0x8,
		VA_INSTANCEDATA = 0x9
	};

	enum VertexFlags : uint16_t
	{
		VF_VERTEX = 1 << VA_POSITION,
		VF_UV = 1 << VA_TEXCOORD0,
		VF_UV_2 = 1 << VA_TEXCOORD1,
		VF_NORMAL = 1 << VA_NORMAL,
		VF_TANGENT = 1 << VA_BINORMAL,
		VF_COLORS = 1 << VA_COLOR,
		VF_SKINNED = 1 << VA_SKINNING,
		VF_LANDDATA = 1 << VA_LANDDATA,
		VF_EYEDATA = 1 << VA_EYEDATA,
		VF_INSTANCEDATA = 1 << VA_INSTANCEDATA,
		VF_FULLPREC = 0x400
	};

	inline bool VertexDescHasFlag(uint64_t desc, VertexFlags flag)
	{
		return ((desc >> 44) & static_cast<uint64_t>(flag)) != 0ull;
	}

	inline uint32_t VertexDescAttrOffset(uint64_t desc, VertexAttribute attr)
	{
		return static_cast<uint32_t>((desc >> (4u * static_cast<uint32_t>(attr) + 2u)) & 0x3Cu);
	}

	inline uint32_t VertexDescStride(uint64_t desc)
	{
		return static_cast<uint32_t>((desc & 0xFull) * sizeof(uint32_t));
	}

	inline float HalfToFloat(uint16_t h)
	{
		const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
		const uint32_t exp = (h >> 10) & 0x1Fu;
		uint32_t mant = h & 0x03FFu;
		uint32_t fBits = 0;
		if (exp == 0) {
			if (mant == 0) {
				fBits = sign;
			} else {
				uint32_t e = 127 - 14;
				while ((mant & 0x0400u) == 0) {
					mant <<= 1;
					--e;
				}
				mant &= 0x03FFu;
				fBits = sign | (e << 23) | (mant << 13);
			}
		} else if (exp == 31) {
			fBits = sign | 0x7F800000u | (mant << 13);
		} else {
			fBits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
		}
		float out = 0.0f;
		std::memcpy(&out, &fBits, sizeof(out));
		return out;
	}

	struct NodeData
	{
		int32_t blockIndex = -1;
		int32_t parentBlock = -1;
		std::string name;
		Transform localTransform{};
		Transform worldTransform{};
		std::vector<int32_t> extraDataRefs;
		std::vector<int32_t> childRefs;
	};

	struct StringExtraData
	{
		std::string name;
		std::string value;
	};

	struct SkinBoneData
	{
		std::string name;
		int32_t nodeBlock = -1;
		Transform skinToBone{};
		float4 boundingSphere{};
		std::vector<std::pair<uint16_t, float>> vertexWeights;
	};

	struct SkinPartitionInfo
	{
		uint16_t numVertices = 0;
		uint16_t numTriangles = 0;
		uint16_t numBones = 0;
		uint16_t numStrips = 0;
		uint16_t numWeightsPerVertex = 0;
		std::vector<uint16_t> bones;
		std::vector<uint16_t> vertexMap;
		std::vector<std::array<uint16_t, 3>> triangles;
		std::vector<std::array<uint16_t, 3>> trueTriangles;
	};

	struct ShapeData
	{
		int32_t blockIndex = -1;
		int32_t parentBlock = -1;
		std::string name;
		Transform localTransform{};
		std::vector<int32_t> extraDataRefs;
		std::string smpXmlPath;

		uint64_t vertexDesc = 0;
		uint32_t vertexSize = 0;
		uint32_t vertexCount = 0;
		std::vector<uint8_t> rawVertexData;
		std::vector<uint32_t> vertexPartition;
		std::vector<std::array<uint16_t, 3>> triangles;

		bool hasSkin = false;
		int32_t skeletonRootBlock = -1;
		Transform overallSkinTransform{};
		std::vector<SkinBoneData> bones;
		std::vector<SkinPartitionInfo> partitions;
	};

	struct NifFile
	{
		std::string headerString;
		uint32_t version = 0;
		uint32_t userVer = 0;
		uint32_t userVer2 = 0;
		std::vector<std::string> blockTypes;
		std::vector<uint16_t> blockTypeIndex;
		std::vector<uint32_t> blockSizes;
		std::vector<std::string> strings;

		std::unordered_map<int32_t, NodeData> nodes;
		std::unordered_map<int32_t, StringExtraData> stringExtraData;
		std::vector<ShapeData> shapes;
		int32_t rootNodeBlock = -1;
		std::string rootSmpXmlPath;

		const NodeData* FindNodeByName(std::string_view name) const
		{
			for (const auto& [idx, n] : nodes) {
				if (EqualsIC(n.name, name))
					return &n;
			}
			return nullptr;
		}

		const ShapeData* FindShapeByName(std::string_view name) const
		{
			for (const auto& s : shapes) {
				if (EqualsIC(s.name, name))
					return &s;
			}
			return nullptr;
		}

		static bool EqualsIC(std::string_view a, std::string_view b)
		{
			if (a.size() != b.size())
				return false;
			for (size_t i = 0; i < a.size(); ++i) {
				if (std::tolower(static_cast<unsigned char>(a[i])) != std::tolower(static_cast<unsigned char>(b[i])))
					return false;
			}
			return true;
		}

		static bool ContainsIC(std::string_view haystack, std::string_view needle)
		{
			if (needle.empty() || haystack.size() < needle.size())
				return false;
			auto it = std::search(haystack.begin(), haystack.end(), needle.begin(), needle.end(),
				[](char a, char b) {
					return std::tolower(static_cast<unsigned char>(a)) == std::tolower(static_cast<unsigned char>(b));
				});
			return it != haystack.end();
		}
	};

	namespace detail
	{
		struct ByteReader
		{
			const uint8_t* data = nullptr;
			size_t size = 0;
			size_t pos = 0;

			bool CanRead(size_t n) const { return pos + n <= size; }

			template <typename T>
			bool Read(T& out)
			{
				if (!CanRead(sizeof(T)))
					return false;
				std::memcpy(&out, data + pos, sizeof(T));
				pos += sizeof(T);
				return true;
			}

			bool ReadBytes(void* dst, size_t n)
			{
				if (!CanRead(n))
					return false;
				if (n > 0)
					std::memcpy(dst, data + pos, n);
				pos += n;
				return true;
			}

			bool ReadShortString(std::string& out)
			{
				uint8_t len = 0;
				if (!Read(len))
					return false;
				out.resize(len);
				return ReadBytes(out.data(), len);
			}

			bool ReadSizedString(std::string& out, uint32_t maxLen = 65536u)
			{
				uint32_t len = 0;
				if (!Read(len) || len > maxLen)
					return false;
				out.resize(len);
				return ReadBytes(out.data(), len);
			}

			bool Skip(size_t n)
			{
				if (!CanRead(n))
					return false;
				pos += n;
				return true;
			}
		};

		inline std::string LookupString(const std::vector<std::string>& strings, int32_t idx)
		{
			if (idx >= 0 && static_cast<size_t>(idx) < strings.size())
				return strings[static_cast<size_t>(idx)];
			return {};
		}

		// NiNode / BSTriShape store translation(3) -> rotation(3x3) -> scale(1)
		inline bool ReadNodeTransform(ByteReader& r, Transform& out)
		{
			if (!r.Read(out.translate))
				return false;
			if (!r.ReadBytes(out.rotate, sizeof(out.rotate)))
				return false;
			if (!r.Read(out.scale))
				return false;
			return true;
		}

		// NiSkinData stores rotation(3x3) -> translation(3) -> scale(1)
		inline bool ReadSkinTransform(ByteReader& r, Transform& out)
		{
			if (!r.ReadBytes(out.rotate, sizeof(out.rotate)))
				return false;
			if (!r.Read(out.translate))
				return false;
			if (!r.Read(out.scale))
				return false;
			return true;
		}
	}

	inline bool LoadNif(const std::filesystem::path& path, NifFile& out, std::string& outErr)
	{
		out = NifFile{};
		std::ifstream in(path, std::ios::binary | std::ios::ate);
		if (!in.is_open()) {
			outErr = "Failed to open NIF file: " + path.string();
			return false;
		}
		const std::streamsize fileSize = in.tellg();
		if (fileSize <= 0) {
			outErr = "Empty NIF file: " + path.string();
			return false;
		}
		in.seekg(0, std::ios::beg);
		std::vector<uint8_t> bytes(static_cast<size_t>(fileSize));
		if (!in.read(reinterpret_cast<char*>(bytes.data()), fileSize)) {
			outErr = "Failed to read NIF bytes: " + path.string();
			return false;
		}

		detail::ByteReader r{ bytes.data(), bytes.size(), 0 };

		// Header line ending in '\n'
		while (r.pos < r.size) {
			const char c = static_cast<char>(r.data[r.pos++]);
			if (c == '\n')
				break;
			if (c != '\r')
				out.headerString.push_back(c);
			if (out.headerString.size() > 256) {
				outErr = "Invalid NIF header line";
				return false;
			}
		}

		uint8_t endian = 0;
		uint32_t numBlocks = 0;
		if (!r.Read(out.version) || !r.Read(endian) || !r.Read(out.userVer) ||
			!r.Read(numBlocks) || !r.Read(out.userVer2)) {
			outErr = "Truncated NIF header";
			return false;
		}
		if (endian != 1 || numBlocks == 0 || numBlocks > 100000u) {
			outErr = "Unsupported NIF endianness or block count";
			return false;
		}

		for (int s = 0; s < 3; ++s) {
			std::string expStr;
			if (!r.ReadShortString(expStr)) {
				outErr = "Truncated NIF export strings";
				return false;
			}
		}

		uint16_t numTypes = 0;
		if (!r.Read(numTypes) || numTypes > 8192u) {
			outErr = "Invalid NIF block type count";
			return false;
		}
		out.blockTypes.resize(numTypes);
		for (uint16_t i = 0; i < numTypes; ++i) {
			if (!r.ReadSizedString(out.blockTypes[i], 2048u)) {
				outErr = "Truncated NIF block type string";
				return false;
			}
		}

		out.blockTypeIndex.resize(numBlocks);
		out.blockSizes.resize(numBlocks);
		if (!r.ReadBytes(out.blockTypeIndex.data(), numBlocks * sizeof(uint16_t)) ||
			!r.ReadBytes(out.blockSizes.data(), numBlocks * sizeof(uint32_t))) {
			outErr = "Truncated NIF block type/size tables";
			return false;
		}

		uint32_t numStrings = 0;
		uint32_t maxStringLen = 0;
		if (!r.Read(numStrings) || !r.Read(maxStringLen) || numStrings > 262144u) {
			outErr = "Invalid NIF string table header";
			return false;
		}
		out.strings.resize(numStrings);
		for (uint32_t i = 0; i < numStrings; ++i) {
			if (!r.ReadSizedString(out.strings[i], 16384u)) {
				outErr = "Truncated NIF string table";
				return false;
			}
		}

		uint32_t numGroups = 0;
		if (!r.Read(numGroups) || numGroups > 65536u || !r.Skip(numGroups * sizeof(uint32_t))) {
			outErr = "Truncated NIF groups table";
			return false;
		}

		struct SkinInstanceRaw
		{
			int32_t block = -1;
			int32_t skinDataRef = -1;
			int32_t skinPartitionRef = -1;
			int32_t skeletonRootRef = -1;
			std::vector<int32_t> boneRefs;
		};
		struct SkinDataRaw
		{
			Transform overallTransform{};
			uint8_t hasVertexWeights = 0;
			struct BoneRaw
			{
				Transform skinToBone{};
				float4 boundingSphere{};
				std::vector<std::pair<uint16_t, float>> weights;
			};
			std::vector<BoneRaw> bones;
		};
		struct SkinPartitionRaw
		{
			uint64_t vertexDesc = 0;
			uint32_t vertexSize = 0;
			uint32_t vertexCount = 0;
			std::vector<uint8_t> rawVertexData;
			std::vector<SkinPartitionInfo> partitions;
			std::vector<std::array<uint16_t, 3>> dedupTriangles;
		};
		struct ShapeRaw
		{
			int32_t blockIndex = -1;
			std::string name;
			Transform localTransform{};
			std::vector<int32_t> extraDataRefs;
			int32_t skinRef = -1;
			uint64_t vertexDesc = 0;
			uint32_t vertexSize = 0;
			uint32_t vertexCount = 0;
			std::vector<uint8_t> rawVertexData;
			std::vector<std::array<uint16_t, 3>> triangles;
		};

		std::unordered_map<int32_t, SkinInstanceRaw> skinInstances;
		std::unordered_map<int32_t, SkinDataRaw> skinDatas;
		std::unordered_map<int32_t, SkinPartitionRaw> skinPartitions;
		std::vector<ShapeRaw> rawShapes;

		for (uint32_t bi = 0; bi < numBlocks; ++bi) {
			const uint32_t bSize = out.blockSizes[bi];
			const size_t blockStart = r.pos;
			if (!r.CanRead(bSize)) {
				outErr = "Truncated NIF block " + std::to_string(bi);
				return false;
			}
			const uint16_t tIdx = out.blockTypeIndex[bi];
			const std::string_view typeName = (tIdx < out.blockTypes.size()) ? std::string_view(out.blockTypes[tIdx]) : std::string_view{};
			detail::ByteReader br{ bytes.data() + blockStart, bSize, 0 };

			if (typeName == "NiStringExtraData") {
				int32_t nameIdx = -1, valIdx = -1;
				if (br.Read(nameIdx) && br.Read(valIdx)) {
					StringExtraData ed{};
					ed.name = detail::LookupString(out.strings, nameIdx);
					ed.value = detail::LookupString(out.strings, valIdx);
					out.stringExtraData[static_cast<int32_t>(bi)] = std::move(ed);
				}
			} else if (typeName == "NiNode" || typeName == "BSFadeNode") {
				NodeData nd{};
				nd.blockIndex = static_cast<int32_t>(bi);
				int32_t nameIdx = -1;
				uint32_t numED = 0;
				if (br.Read(nameIdx) && br.Read(numED) && numED <= 4096u) {
					nd.name = detail::LookupString(out.strings, nameIdx);
					nd.extraDataRefs.resize(numED);
					if (br.ReadBytes(nd.extraDataRefs.data(), numED * sizeof(int32_t))) {
						int32_t controllerRef = -1;
						uint32_t flags = 0;
						int32_t collisionRef = -1;
						if (br.Read(controllerRef) && br.Read(flags) &&
							detail::ReadNodeTransform(br, nd.localTransform) && br.Read(collisionRef)) {
							uint32_t numChildren = 0;
							if (br.Read(numChildren) && numChildren <= 16384u) {
								nd.childRefs.resize(numChildren);
								br.ReadBytes(nd.childRefs.data(), numChildren * sizeof(int32_t));
							}
						}
					}
					if (out.rootNodeBlock < 0)
						out.rootNodeBlock = nd.blockIndex;
					out.nodes[nd.blockIndex] = std::move(nd);
				}
			} else if (typeName == "BSTriShape" || typeName == "BSDynamicTriShape") {
				ShapeRaw sr{};
				sr.blockIndex = static_cast<int32_t>(bi);
				int32_t nameIdx = -1;
				uint32_t numED = 0;
				if (br.Read(nameIdx) && br.Read(numED) && numED <= 4096u) {
					sr.name = detail::LookupString(out.strings, nameIdx);
					sr.extraDataRefs.resize(numED);
					br.ReadBytes(sr.extraDataRefs.data(), numED * sizeof(int32_t));
					int32_t controllerRef = -1, collisionRef = -1;
					uint32_t flags = 0;
					float4 boundSphere{};
					int32_t shaderRef = -1, alphaRef = -1;
					if (br.Read(controllerRef) && br.Read(flags) &&
						detail::ReadNodeTransform(br, sr.localTransform) &&
						br.Read(collisionRef) && br.Read(boundSphere) &&
						br.Read(sr.skinRef) && br.Read(shaderRef) && br.Read(alphaRef) &&
						br.Read(sr.vertexDesc)) {
						uint32_t numTris = 0;
						uint16_t numVerts = 0;
						uint32_t dataSize = 0;
						if (br.Read(numTris) && br.Read(numVerts) && br.Read(dataSize)) {
							uint32_t dynDataSize = 0;
							if (typeName == "BSDynamicTriShape") {
								br.Read(dynDataSize);
							}
							const uint32_t stride = VertexDescStride(sr.vertexDesc);
							sr.vertexSize = stride;
							sr.vertexCount = numVerts;
							if (dataSize > 0 && br.CanRead(dataSize)) {
								sr.rawVertexData.resize(dataSize);
								br.ReadBytes(sr.rawVertexData.data(), dataSize);
							}
							if (numTris > 0 && br.CanRead(static_cast<size_t>(numTris) * 6)) {
								sr.triangles.resize(numTris);
								br.ReadBytes(sr.triangles.data(), static_cast<size_t>(numTris) * 6);
							}
							if (typeName == "BSDynamicTriShape" && dynDataSize > 0 && br.CanRead(dynDataSize)) {
								// Optional dynamic morph positions: float4[numVerts]
								std::vector<float4> dynVerts(numVerts);
								if (dynDataSize >= static_cast<uint32_t>(numVerts) * sizeof(float4)) {
									br.ReadBytes(dynVerts.data(), static_cast<size_t>(numVerts) * sizeof(float4));
									const uint32_t uvOff = VertexDescAttrOffset(sr.vertexDesc, VA_TEXCOORD0);
									const bool halfPos = (uvOff == 8);
									if (!halfPos && stride >= 16 && sr.rawVertexData.size() >= static_cast<size_t>(numVerts) * stride) {
										for (uint16_t v = 0; v < numVerts; ++v) {
											std::memcpy(sr.rawVertexData.data() + static_cast<size_t>(v) * stride, &dynVerts[v], 12);
										}
									}
								}
							}
							rawShapes.push_back(std::move(sr));
						}
					}
				}
			} else if (typeName == "NiSkinInstance" || typeName == "BSDismemberSkinInstance") {
				SkinInstanceRaw si{};
				si.block = static_cast<int32_t>(bi);
				uint32_t numBones = 0;
				if (br.Read(si.skinDataRef) && br.Read(si.skinPartitionRef) &&
					br.Read(si.skeletonRootRef) && br.Read(numBones) && numBones <= 16384u) {
					si.boneRefs.resize(numBones);
					br.ReadBytes(si.boneRefs.data(), numBones * sizeof(int32_t));
					skinInstances[si.block] = std::move(si);
				}
			} else if (typeName == "NiSkinData") {
				SkinDataRaw sd{};
				uint32_t numBones = 0;
				if (detail::ReadSkinTransform(br, sd.overallTransform) &&
					br.Read(numBones) && br.Read(sd.hasVertexWeights) && numBones <= 16384u) {
					sd.bones.resize(numBones);
					for (uint32_t b = 0; b < numBones; ++b) {
						auto& brw = sd.bones[b];
						uint16_t numVerts = 0;
						if (!detail::ReadSkinTransform(br, brw.skinToBone) ||
							!br.Read(brw.boundingSphere) || !br.Read(numVerts)) {
							break;
						}
						if (sd.hasVertexWeights != 0 && numVerts > 0) {
							brw.weights.resize(numVerts);
							for (uint16_t k = 0; k < numVerts; ++k) {
								uint16_t vIdx = 0;
								float w = 0.0f;
								if (!br.Read(vIdx) || !br.Read(w))
									break;
								brw.weights[k] = { vIdx, w };
							}
						}
					}
					skinDatas[static_cast<int32_t>(bi)] = std::move(sd);
				}
			} else if (typeName == "NiSkinPartition") {
				SkinPartitionRaw sp{};
				uint32_t numParts = 0, dataSize = 0;
				if (br.Read(numParts) && br.Read(dataSize) && br.Read(sp.vertexSize) && br.Read(sp.vertexDesc)) {
					if (sp.vertexSize == 0)
						sp.vertexSize = VertexDescStride(sp.vertexDesc);
					if (dataSize > 0 && br.CanRead(dataSize)) {
						sp.rawVertexData.resize(dataSize);
						br.ReadBytes(sp.rawVertexData.data(), dataSize);
						sp.vertexCount = (sp.vertexSize > 0) ? (dataSize / sp.vertexSize) : 0u;
					}
					std::unordered_set<uint64_t> seenTris;
					auto addUniqueTri = [&](uint16_t a, uint16_t b, uint16_t c) {
						if (a == b || b == c || c == a)
							return;
						const uint64_t key =
							(static_cast<uint64_t>(a) << 32) |
							(static_cast<uint64_t>(b) << 16) |
							static_cast<uint64_t>(c);
						if (seenTris.insert(key).second) {
							sp.dedupTriangles.push_back({ a, b, c });
						}
					};

					sp.partitions.reserve(numParts);
					for (uint32_t pi = 0; pi < numParts; ++pi) {
						SkinPartitionInfo p{};
						if (!br.Read(p.numVertices) || !br.Read(p.numTriangles) ||
							!br.Read(p.numBones) || !br.Read(p.numStrips) || !br.Read(p.numWeightsPerVertex)) {
							break;
						}
						if (p.numBones > 0) {
							p.bones.resize(p.numBones);
							br.ReadBytes(p.bones.data(), p.numBones * sizeof(uint16_t));
						}
						uint8_t hasVMap = 0;
						br.Read(hasVMap);
						if (hasVMap != 0 && p.numVertices > 0) {
							p.vertexMap.resize(p.numVertices);
							br.ReadBytes(p.vertexMap.data(), p.numVertices * sizeof(uint16_t));
						}
						uint8_t hasVWts = 0;
						br.Read(hasVWts);
						if (hasVWts != 0 && p.numVertices > 0 && p.numWeightsPerVertex > 0) {
							br.Skip(static_cast<size_t>(p.numVertices) * p.numWeightsPerVertex * sizeof(float));
						}
						std::vector<uint16_t> stripLengths(p.numStrips);
						if (p.numStrips > 0)
							br.ReadBytes(stripLengths.data(), p.numStrips * sizeof(uint16_t));
						uint8_t hasFaces = 0;
						br.Read(hasFaces);
						if (hasFaces != 0) {
							if (p.numStrips > 0) {
								for (uint16_t sl : stripLengths)
									br.Skip(static_cast<size_t>(sl) * sizeof(uint16_t));
							} else if (p.numTriangles > 0) {
								p.triangles.resize(p.numTriangles);
								br.ReadBytes(p.triangles.data(), static_cast<size_t>(p.numTriangles) * 6);
							}
						}
						uint8_t hasBoneIdx = 0;
						br.Read(hasBoneIdx);
						if (hasBoneIdx != 0 && p.numVertices > 0 && p.numWeightsPerVertex > 0) {
							br.Skip(static_cast<size_t>(p.numVertices) * p.numWeightsPerVertex);
						}

						// Skyrim SE (userVer2 == 100) trailing partition metadata + trueTriangles
						if (out.userVer2 >= 100 && br.CanRead(10)) {
							uint8_t lodLevel = 0, globalVB = 0;
							uint64_t partVDesc = 0;
							br.Read(lodLevel);
							br.Read(globalVB);
							br.Read(partVDesc);
							if (p.numTriangles > 0 && br.CanRead(static_cast<size_t>(p.numTriangles) * 6)) {
								p.trueTriangles.resize(p.numTriangles);
								br.ReadBytes(p.trueTriangles.data(), static_cast<size_t>(p.numTriangles) * 6);
								for (const auto& t : p.trueTriangles) {
									addUniqueTri(t[0], t[1], t[2]);
								}
							}
						}
						if (p.trueTriangles.empty() && !p.triangles.empty()) {
							for (const auto& t : p.triangles) {
								if (!p.vertexMap.empty() && t[0] < p.vertexMap.size() && t[1] < p.vertexMap.size() && t[2] < p.vertexMap.size()) {
									addUniqueTri(p.vertexMap[t[0]], p.vertexMap[t[1]], p.vertexMap[t[2]]);
								} else {
									addUniqueTri(t[0], t[1], t[2]);
								}
							}
						}
						sp.partitions.push_back(std::move(p));
					}
					skinPartitions[static_cast<int32_t>(bi)] = std::move(sp);
				}
			}

			r.pos = blockStart + bSize;
		}

		// Link parent blocks and compute hierarchical world transforms for all NiNodes
		std::unordered_map<int32_t, int32_t> childToParent;
		for (auto& [idx, nd] : out.nodes) {
			for (int32_t c : nd.childRefs) {
				if (c >= 0)
					childToParent[c] = idx;
			}
		}
		for (auto& [idx, nd] : out.nodes) {
			if (auto pit = childToParent.find(idx); pit != childToParent.end())
				nd.parentBlock = pit->second;
		}

		// DFS from root nodes to propagate world = parentWorld * local
		std::vector<std::pair<int32_t, Transform>> stack;
		for (const auto& [idx, nd] : out.nodes) {
			if (nd.parentBlock < 0)
				stack.push_back({ idx, Transform{} });
		}
		std::unordered_set<int32_t> visitedNodes;
		while (!stack.empty()) {
			auto [nid, parentWorld] = stack.back();
			stack.pop_back();
			if (!visitedNodes.insert(nid).second)
				continue;
			auto nit = out.nodes.find(nid);
			if (nit == out.nodes.end())
				continue;
			nit->second.worldTransform = parentWorld * nit->second.localTransform;
			for (int32_t c : nit->second.childRefs) {
				if (out.nodes.contains(c))
					stack.push_back({ c, nit->second.worldTransform });
			}
		}

		auto findSmpInExtraData = [&](const std::vector<int32_t>& refs) -> std::string {
			for (int32_t edRef : refs) {
				if (auto eit = out.stringExtraData.find(edRef); eit != out.stringExtraData.end()) {
					if (NifFile::ContainsIC(eit->second.name, "HDT Skinned Mesh Physics") && !eit->second.value.empty())
						return eit->second.value;
				}
			}
			return {};
		};
		if (out.rootNodeBlock >= 0) {
			if (auto nit = out.nodes.find(out.rootNodeBlock); nit != out.nodes.end())
				out.rootSmpXmlPath = findSmpInExtraData(nit->second.extraDataRefs);
		}

		// Assemble ShapeData entries
		out.shapes.reserve(rawShapes.size());
		for (auto& rs : rawShapes) {
			ShapeData sd{};
			sd.blockIndex = rs.blockIndex;
			if (auto pit = childToParent.find(rs.blockIndex); pit != childToParent.end())
				sd.parentBlock = pit->second;
			sd.name = std::move(rs.name);
			sd.localTransform = rs.localTransform;
			sd.extraDataRefs = std::move(rs.extraDataRefs);

			// Walk shape -> parent nodes for HDT SMP XML path
			sd.smpXmlPath = findSmpInExtraData(sd.extraDataRefs);
			if (sd.smpXmlPath.empty()) {
				int32_t curParent = sd.parentBlock;
				for (int depth = 0; curParent >= 0 && depth < 16; ++depth) {
					if (auto nit = out.nodes.find(curParent); nit != out.nodes.end()) {
						sd.smpXmlPath = findSmpInExtraData(nit->second.extraDataRefs);
						if (!sd.smpXmlPath.empty())
							break;
						curParent = nit->second.parentBlock;
					} else {
						break;
					}
				}
			}
			if (sd.smpXmlPath.empty())
				sd.smpXmlPath = out.rootSmpXmlPath;

			if (rs.skinRef >= 0 && skinInstances.contains(rs.skinRef)) {
				const auto& si = skinInstances[rs.skinRef];
				sd.hasSkin = true;
				sd.skeletonRootBlock = si.skeletonRootRef;

				auto spIt = skinPartitions.find(si.skinPartitionRef);
				auto sdIt = skinDatas.find(si.skinDataRef);

				if (spIt != skinPartitions.end()) {
					const auto& sp = spIt->second;
					sd.vertexDesc = sp.vertexDesc != 0 ? sp.vertexDesc : rs.vertexDesc;
					sd.vertexSize = sp.vertexSize != 0 ? sp.vertexSize : rs.vertexSize;
					sd.vertexCount = sp.vertexCount;
					sd.rawVertexData = sp.rawVertexData;
					sd.triangles = sp.dedupTriangles;
					sd.partitions = sp.partitions;
				} else {
					sd.vertexDesc = rs.vertexDesc;
					sd.vertexSize = rs.vertexSize;
					sd.vertexCount = rs.vertexCount;
					sd.rawVertexData = rs.rawVertexData;
					sd.triangles = rs.triangles;
				}

				if (sdIt != skinDatas.end()) {
					sd.overallSkinTransform = sdIt->second.overallTransform;
				}

				const size_t numBones = si.boneRefs.size();
				sd.bones.resize(numBones);
				for (size_t b = 0; b < numBones; ++b) {
					auto& bd = sd.bones[b];
					bd.nodeBlock = si.boneRefs[b];
					if (auto nit = out.nodes.find(bd.nodeBlock); nit != out.nodes.end())
						bd.name = nit->second.name;
					if (sdIt != skinDatas.end() && b < sdIt->second.bones.size()) {
						bd.skinToBone = sdIt->second.bones[b].skinToBone;
						bd.boundingSphere = sdIt->second.bones[b].boundingSphere;
						bd.vertexWeights = sdIt->second.bones[b].weights;
					}
				}

				if (sd.vertexCount > 0) {
					sd.vertexPartition.assign(sd.vertexCount, 0u);
					for (uint32_t pi = 0; pi < sd.partitions.size(); ++pi) {
						for (uint16_t gv : sd.partitions[pi].vertexMap) {
							if (gv < sd.vertexCount)
								sd.vertexPartition[gv] = pi;
						}
					}
				}
			} else {
				sd.hasSkin = false;
				sd.vertexDesc = rs.vertexDesc;
				sd.vertexSize = rs.vertexSize;
				sd.vertexCount = rs.vertexCount;
				sd.rawVertexData = std::move(rs.rawVertexData);
				sd.triangles = std::move(rs.triangles);
			}

			out.shapes.push_back(std::move(sd));
		}

		return true;
	}
}
