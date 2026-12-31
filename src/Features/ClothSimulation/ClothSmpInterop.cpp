#include "ClothSmpInterop.h"

#include <RE/A/Actor.h>
#include <RE/B/BSResourceNiBinaryStream.h>
#include <RE/B/BipedAnim.h>
#include <RE/F/FunctionArguments.h>
#include <RE/I/IStackCallbackFunctor.h>
#include <RE/T/TESForm.h>
#include <RE/T/TESNPC.h>
#include <RE/T/TESObjectARMA.h>
#include <RE/V/VirtualMachine.h>
#include <Windows.h>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>
#include <sstream>

namespace ClothSim
{
	namespace
	{
		// =========================================================================
		// Minimal ABI-compatible declarations for FSMP v2.x (DaymareOn/hdtSMP64)
		// =========================================================================
		namespace FsmpAbi
		{
			struct Version
			{
				int major;
				int minor;
				int patch;
			};

			struct VersionInfo
			{
				Version interfaceVersion;
				Version bulletVersion;
			};

			enum class MeshKind : uint8_t
			{
				Armor = 0,
				HeadPart = 1
			};

			struct IMeshClaimContext
			{
				virtual ~IMeshClaimContext() = default;
				virtual MeshKind getKind() const = 0;
				virtual const char* getPhysicsFile() const = 0;
				virtual RE::Actor* getActor() const = 0;
				virtual RE::NiNode* getSkeleton() const = 0;
				virtual RE::NiAVObject* getModel() const = 0;
				virtual const char* getMergedBoneName(const char* originalName) const = 0;
			};

			struct MeshOwnerInfo
			{
				const char* name = nullptr;
				int32_t priority = 0;
			};

			struct IMeshClaim
			{
				virtual void release() = 0;

			protected:
				~IMeshClaim() = default;
			};

			struct IMeshOwner
			{
				virtual ~IMeshOwner() = default;
				virtual IMeshClaim* claim(const IMeshClaimContext& context) = 0;
			};

			struct PluginInterfacePrefix
			{
				virtual ~PluginInterfacePrefix() = default;                  // 0
				virtual const VersionInfo& getVersionInfo() const = 0;       // 1
				virtual void addListenerPre(void*) = 0;                      // 2
				virtual void removeListenerPre(void*) = 0;                   // 3
				virtual void addListenerPost(void*) = 0;                     // 4
				virtual void removeListenerPost(void*) = 0;                  // 5
				virtual void addMeshOwner(IMeshOwner*, const MeshOwnerInfo&) = 0;  // 6
				virtual void removeMeshOwner(IMeshOwner*) = 0;               // 7
				virtual void reloadActorPhysics(RE::Actor*) = 0;             // 8
			};

			class ClothMeshClaim final : public IMeshClaim
			{
			public:
				void release() override { delete this; }
			};

			class ClothMeshOwner final : public IMeshOwner
			{
			public:
				ClothMeshOwner(SmpImporter* a_importer, const bool* a_enabledFlag) :
					importer(a_importer), enabledFlag(a_enabledFlag)
				{}

				IMeshClaim* claim(const IMeshClaimContext& a_ctx) override
				{
					if (!enabledFlag || !*enabledFlag || !importer)
						return nullptr;
					if (a_ctx.getKind() != MeshKind::Armor)
						return nullptr;
					const char* xmlPath = a_ctx.getPhysicsFile();
					if (!xmlPath || xmlPath[0] == '\0')
						return nullptr;
					SmpXmlProfile profile{};
					if (!importer->LoadOrImportSmpXml(xmlPath, profile))
						return nullptr;
					// Only claim pure-cloth systems; leave hybrid body+cloth XMLs in FSMP so breast/butt physics keep running
					if (profile.hasBodyPhysicsBones || profile.dynamicClothBones.empty())
						return nullptr;
					logger::info("[ClothSimulation] Claimed SMP armor mesh '{}' via FSMP IMeshOwner", xmlPath);
					return new ClothMeshClaim();
				}

			private:
				SmpImporter* importer;
				const bool* enabledFlag;
			};
		}

		std::string ToLowerCopy(std::string_view a_str)
		{
			std::string out(a_str);
			std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
				return static_cast<char>(std::tolower(c));
			});
			return out;
		}

		bool ContainsCaseInsensitive(std::string_view a_haystack, std::string_view a_needle)
		{
			if (a_needle.empty() || a_haystack.size() < a_needle.size())
				return false;
			auto it = std::search(
				a_haystack.begin(), a_haystack.end(),
				a_needle.begin(), a_needle.end(),
				[](char a_lhs, char a_rhs) {
					return std::tolower(static_cast<unsigned char>(a_lhs)) == std::tolower(static_cast<unsigned char>(a_rhs));
				});
			return it != a_haystack.end();
		}

		bool EqualsCaseInsensitive(std::string_view a_lhs, std::string_view a_rhs)
		{
			if (a_lhs.size() != a_rhs.size())
				return false;
			for (size_t i = 0; i < a_lhs.size(); ++i) {
				if (std::tolower(static_cast<unsigned char>(a_lhs[i])) != std::tolower(static_cast<unsigned char>(a_rhs[i])))
					return false;
			}
			return true;
		}

		std::string NormalizeRelPath(std::string_view a_path)
		{
			std::string out(a_path);
			std::replace(out.begin(), out.end(), '/', '\\');
			while (!out.empty() && (out.front() == '\\' || out.front() == ' '))
				out.erase(out.begin());
			while (!out.empty() && (out.back() == ' ' || out.back() == '\r' || out.back() == '\n'))
				out.pop_back();
			if (out.size() >= 5 && EqualsCaseInsensitive(std::string_view(out).substr(0, 5), "data\\"))
				out.erase(0, 5);
			return out;
		}

		uint64_t Fnv1a64(std::string_view a_str)
		{
			uint64_t h = 14695981039346656037ULL;
			for (unsigned char c : a_str) {
				h ^= static_cast<uint64_t>(std::tolower(c));
				h *= 1099511628211ULL;
			}
			return h;
		}

		bool IsBodyPhysicsBoneKeyword(std::string_view a_name)
		{
			return ContainsCaseInsensitive(a_name, "breast") ||
			       ContainsCaseInsensitive(a_name, "butt") ||
			       ContainsCaseInsensitive(a_name, "belly") ||
			       ContainsCaseInsensitive(a_name, "vagina") ||
			       ContainsCaseInsensitive(a_name, "pussy") ||
			       ContainsCaseInsensitive(a_name, "genital") ||
			       ContainsCaseInsensitive(a_name, "labia") ||
			       ContainsCaseInsensitive(a_name, "anus") ||
			       ContainsCaseInsensitive(a_name, "nipple") ||
			       ContainsCaseInsensitive(a_name, "penis") ||
			       ContainsCaseInsensitive(a_name, "clit");
		}

		std::string StripXmlComments(std::string_view a_src)
		{
			std::string out;
			out.reserve(a_src.size());
			size_t pos = 0;
			while (pos < a_src.size()) {
				const size_t start = a_src.find("<!--", pos);
				if (start == std::string_view::npos) {
					out.append(a_src.substr(pos));
					break;
				}
				out.append(a_src.substr(pos, start - pos));
				const size_t end = a_src.find("-->", start + 4);
				if (end == std::string_view::npos)
					break;
				pos = end + 3;
			}
			return out;
		}

		bool ExtractXmlAttr(std::string_view a_tag, std::string_view a_attrName, std::string& a_outVal)
		{
			const std::string needle = std::string(a_attrName) + "=";
			size_t pos = 0;
			while (pos < a_tag.size()) {
				const size_t found = a_tag.find(needle, pos);
				if (found == std::string_view::npos)
					return false;
				if (found > 0 && !std::isspace(static_cast<unsigned char>(a_tag[found - 1]))) {
					pos = found + 1;
					continue;
				}
				size_t q = found + needle.size();
				while (q < a_tag.size() && std::isspace(static_cast<unsigned char>(a_tag[q])))
					++q;
				if (q >= a_tag.size() || (a_tag[q] != '"' && a_tag[q] != '\''))
					return false;
				const char quote = a_tag[q++];
				const size_t endQ = a_tag.find(quote, q);
				if (endQ == std::string_view::npos)
					return false;
				a_outVal.assign(a_tag.substr(q, endQ - q));
				return true;
			}
			return false;
		}

		bool ParseFloatTagBody(std::string_view a_block, std::string_view a_tagName, float& a_outVal)
		{
			const std::string openTag = "<" + std::string(a_tagName) + ">";
			const std::string closeTag = "</" + std::string(a_tagName) + ">";
			const size_t s = a_block.find(openTag);
			if (s == std::string_view::npos)
				return false;
			const size_t e = a_block.find(closeTag, s + openTag.size());
			if (e == std::string_view::npos)
				return false;
			try {
				std::string num(a_block.substr(s + openTag.size(), e - (s + openTag.size())));
				a_outVal = std::stof(num);
				return std::isfinite(a_outVal);
			} catch (...) {
				return false;
			}
		}

		bool ParseVec3TagAttrs(std::string_view a_block, std::string_view a_tagName, float3& a_outVec)
		{
			const std::string openPrefix = "<" + std::string(a_tagName);
			const size_t s = a_block.find(openPrefix);
			if (s == std::string_view::npos)
				return false;
			const size_t e = a_block.find('>', s);
			if (e == std::string_view::npos)
				return false;
			const std::string_view tag = a_block.substr(s, e - s + 1);
			std::string sx, sy, sz;
			try {
				if (ExtractXmlAttr(tag, "x", sx))
					a_outVec.x = std::stof(sx);
				if (ExtractXmlAttr(tag, "y", sy))
					a_outVec.y = std::stof(sy);
				if (ExtractXmlAttr(tag, "z", sz))
					a_outVec.z = std::stof(sz);
				return std::isfinite(a_outVec.x) && std::isfinite(a_outVec.y) && std::isfinite(a_outVec.z);
			} catch (...) {
				return false;
			}
		}

		struct BoneDefaults
		{
			float mass = 0.0f;
			float inertiaAvg = 5.0f;
			float linearDamping = 0.5f;
			float angularDamping = 0.5f;
			float friction = 0.25f;
			float gravityFactor = 1.0f;
			float marginMultiplier = 1.0f;
		};

		void ApplyBoneParams(std::string_view a_block, BoneDefaults& a_dst)
		{
			float v = 0.0f;
			if (ParseFloatTagBody(a_block, "mass", v))
				a_dst.mass = v;
			float3 inertiaVec{ 0.0f, 0.0f, 0.0f };
			if (ParseVec3TagAttrs(a_block, "inertia", inertiaVec)) {
				const float avg = (std::abs(inertiaVec.x) + std::abs(inertiaVec.y) + std::abs(inertiaVec.z)) / 3.0f;
				if (avg > 0.001f)
					a_dst.inertiaAvg = avg;
			}
			if (ParseFloatTagBody(a_block, "linearDamping", v))
				a_dst.linearDamping = v;
			if (ParseFloatTagBody(a_block, "angularDamping", v))
				a_dst.angularDamping = v;
			if (ParseFloatTagBody(a_block, "friction", v))
				a_dst.friction = v;
			if (ParseFloatTagBody(a_block, "gravity-factor", v))
				a_dst.gravityFactor = v;
			if (ParseFloatTagBody(a_block, "margin-multiplier", v))
				a_dst.marginMultiplier = v;
		}
	}

	std::string_view StripSmpAutoRenamePrefix(std::string_view a_boneName)
	{
		constexpr std::string_view kPrefix = "hdtSSEPhysics_AutoRename_";
		if (a_boneName.size() > kPrefix.size() &&
			EqualsCaseInsensitive(a_boneName.substr(0, kPrefix.size()), kPrefix)) {
			const size_t spacePos = a_boneName.find(' ', kPrefix.size());
			if (spacePos != std::string_view::npos && spacePos + 1 < a_boneName.size())
				return a_boneName.substr(spacePos + 1);
		}
		return a_boneName;
	}

	std::string FindSmpPhysicsXmlPath(const RE::BSGeometry* a_geometry)
	{
		if (!a_geometry)
			return {};

		const RE::NiAVObject* cur = a_geometry;
		for (int depth = 0; cur && depth <= 8; ++depth) {
			if (auto* ed = cur->GetExtraData<RE::NiStringExtraData>("HDT Skinned Mesh Physics Object");
				ed && ed->value && ed->value[0] != '\0') {
				return ed->value;
			}
			// Fallback: case-insensitive scan of extraData list in case key casing differs
			const uint16_t edCount = cur->GetExtraDataSize();
			for (uint16_t i = 0; i < edCount; ++i) {
				if (auto* rawEd = cur->GetExtraDataAt(i); rawEd && !rawEd->GetName().empty() &&
					ContainsCaseInsensitive(rawEd->GetName().c_str(), "HDT Skinned Mesh Physics")) {
					if (auto* strEd = netimmerse_cast<RE::NiStringExtraData*>(rawEd); strEd && strEd->value && strEd->value[0] != '\0')
						return strEd->value;
				}
			}
			// Stop walking once we reach the actor skeleton root node
			if (!cur->name.empty() && EqualsCaseInsensitive(cur->name.c_str(), "NPC Root [Root]"))
				break;
			cur = cur->parent;
		}
		return {};
	}

	void SmpImporter::EnsureEmptyXmlExists()
	{
		if (emptyXmlEnsured)
			return;
		std::error_code ec;
		const std::filesystem::path dir = std::filesystem::path("Data") / kCacheDirRelative;
		std::filesystem::create_directories(dir, ec);
		const std::filesystem::path emptyPath = dir / "empty_smp.xml";
		if (!std::filesystem::exists(emptyPath, ec)) {
			std::ofstream out(emptyPath, std::ios::binary | std::ios::trunc);
			if (out.is_open()) {
				out << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<system></system>\n";
			}
		}
		emptyXmlEnsured = true;
	}

	namespace
	{
		bool TryParseArmaNodeName(std::string_view a_name, RE::FormID& a_outArmaId, int& a_outSex)
		{
			// Skyrim formats armor wrapper NiNodes as " (XXXXXXXX)[S]/ (YYYYYYYY) [ WW%]"
			const size_t openParen = a_name.find('(');
			if (openParen == std::string_view::npos)
				return false;
			const size_t closeParen = a_name.find(')', openParen + 1);
			if (closeParen == std::string_view::npos || closeParen <= openParen + 1)
				return false;
			const std::string_view hexView = a_name.substr(openParen + 1, closeParen - openParen - 1);
			if (hexView.size() != 8)
				return false;
			for (char c : hexView) {
				if (!std::isxdigit(static_cast<unsigned char>(c)))
					return false;
			}
			try {
				a_outArmaId = static_cast<RE::FormID>(std::stoul(std::string(hexView), nullptr, 16));
			} catch (...) {
				return false;
			}
			a_outSex = 1;  // Default female fallback
			const size_t openBracket = a_name.find('[', closeParen + 1);
			if (openBracket != std::string_view::npos && openBracket + 2 < a_name.size() && a_name[openBracket + 2] == ']') {
				if (a_name[openBracket + 1] == '0')
					a_outSex = 0;
				else if (a_name[openBracket + 1] == '1')
					a_outSex = 1;
			}
			return a_outArmaId != 0;
		}

		std::string GetArmaModelPath(const RE::TESObjectARMA* a_arma, int a_preferredSex)
		{
			if (!a_arma)
				return {};
			const int primary = (a_preferredSex == 0) ? 0 : 1;
			const int fallback = 1 - primary;
			if (a_arma->bipedModels[primary].model.c_str() && a_arma->bipedModels[primary].model[0] != '\0')
				return a_arma->bipedModels[primary].model.c_str();
			if (a_arma->bipedModels[fallback].model.c_str() && a_arma->bipedModels[fallback].model[0] != '\0')
				return a_arma->bipedModels[fallback].model.c_str();
			return {};
		}

		bool IsAncestorOrSame(const RE::NiAVObject* a_ancestor, const RE::NiAVObject* a_node)
		{
			for (const RE::NiAVObject* cur = a_node; cur; cur = cur->parent) {
				if (cur == a_ancestor)
					return true;
			}
			return false;
		}

		bool ReadExact(RE::BSResourceNiBinaryStream& a_stream, void* a_dst, uint32_t a_bytes)
		{
			if (a_bytes == 0)
				return true;
			return a_stream.read(static_cast<uint8_t*>(a_dst), a_bytes);
		}
	}

	std::string SmpImporter::ResolveXmlPathFromNif(const std::string& a_nifRelPath)
	{
		std::string norm = NormalizeRelPath(a_nifRelPath);
		if (norm.empty())
			return {};
		if (norm.size() < 7 || !EqualsCaseInsensitive(std::string_view(norm).substr(0, 7), "meshes\\"))
			norm = "meshes\\" + norm;

		const std::string key = ToLowerCopy(norm);
		{
			std::lock_guard lock(mutex);
			if (auto it = nifXmlCache.find(key); it != nifXmlCache.end())
				return it->second;
		}

		std::string result;
		RE::BSResourceNiBinaryStream stream(norm);
		if (stream.good()) {
			// Read header line up to '\n' (max 256 bytes)
			std::string headerLine;
			headerLine.reserve(64);
			bool sawNewline = false;
			for (int i = 0; i < 256; ++i) {
				char ch = 0;
				if (!stream.get(ch))
					break;
				if (ch == '\n') {
					sawNewline = true;
					break;
				}
				headerLine.push_back(ch);
			}

			bool parseOk = sawNewline && headerLine.starts_with("Gamebryo File Format");
			uint32_t ver = 0, userVer = 0, numBlocks = 0, userVer2 = 0;
			uint8_t endian = 0;
			if (parseOk) {
				parseOk = ReadExact(stream, &ver, 4) &&
				          ReadExact(stream, &endian, 1) &&
				          ReadExact(stream, &userVer, 4) &&
				          ReadExact(stream, &numBlocks, 4) &&
				          ReadExact(stream, &userVer2, 4) &&
				          endian == 1 &&
				          numBlocks > 0 && numBlocks <= 65536u;
			}

			// Skip 3 export strings (1-byte length prefix each, Skyrim SE userVer >= 12)
			if (parseOk) {
				for (int s = 0; s < 3; ++s) {
					uint8_t len = 0;
					if (!ReadExact(stream, &len, 1)) {
						parseOk = false;
						break;
					}
					if (len > 0)
						stream.seek(static_cast<int32_t>(len));
				}
			}

			// Block type names
			std::vector<std::string> types;
			if (parseOk) {
				uint16_t numTypes = 0;
				parseOk = ReadExact(stream, &numTypes, 2) && numTypes <= 4096u;
				if (parseOk) {
					types.resize(numTypes);
					for (uint16_t t = 0; t < numTypes; ++t) {
						uint32_t len = 0;
						if (!ReadExact(stream, &len, 4) || len > 1024u) {
							parseOk = false;
							break;
						}
						if (len > 0) {
							types[t].resize(len);
							if (!ReadExact(stream, types[t].data(), len)) {
								parseOk = false;
								break;
							}
						}
					}
				}
			}

			// Block type indices & sizes
			std::vector<uint16_t> typeIndices;
			std::vector<uint32_t> blockSizes;
			if (parseOk) {
				typeIndices.resize(numBlocks);
				blockSizes.resize(numBlocks);
				parseOk = ReadExact(stream, typeIndices.data(), numBlocks * 2u) &&
				          ReadExact(stream, blockSizes.data(), numBlocks * 4u);
			}

			// String table
			std::vector<std::string> strings;
			if (parseOk) {
				uint32_t numStrings = 0, maxStringLen = 0;
				parseOk = ReadExact(stream, &numStrings, 4) &&
				          ReadExact(stream, &maxStringLen, 4) &&
				          numStrings <= 65536u;
				if (parseOk) {
					strings.resize(numStrings);
					for (uint32_t s = 0; s < numStrings; ++s) {
						uint32_t len = 0;
						if (!ReadExact(stream, &len, 4) || len > 4096u) {
							parseOk = false;
							break;
						}
						if (len > 0) {
							strings[s].resize(len);
							if (!ReadExact(stream, strings[s].data(), len)) {
								parseOk = false;
								break;
							}
						}
					}
				}
			}

			// Groups table
			if (parseOk) {
				uint32_t numGroups = 0;
				parseOk = ReadExact(stream, &numGroups, 4) && numGroups <= 4096u;
				if (parseOk && numGroups > 0)
					stream.seek(static_cast<int32_t>(numGroups * 4u));
			}

			// Scan only NiStringExtraData blocks (nameStringIdx, valueStringIdx)
			if (parseOk) {
				for (uint32_t i = 0; i < numBlocks; ++i) {
					const uint16_t ti = typeIndices[i];
					const uint32_t sz = blockSizes[i];
					const bool isStrEd = (ti < types.size() && types[ti] == "NiStringExtraData");
					if (isStrEd && sz >= 8u) {
						uint32_t nameIdx = 0, valIdx = 0;
						if (!ReadExact(stream, &nameIdx, 4) || !ReadExact(stream, &valIdx, 4))
							break;
						if (sz > 8u)
							stream.seek(static_cast<int32_t>(sz - 8u));
						if (nameIdx < strings.size() && valIdx < strings.size() &&
							ContainsCaseInsensitive(strings[nameIdx], "HDT Skinned Mesh Physics") &&
							!strings[valIdx].empty()) {
							result = strings[valIdx];
							break;
						}
					} else if (sz > 0u) {
						stream.seek(static_cast<int32_t>(sz));
					}
				}
			}
		}

		std::lock_guard lock(mutex);
		nifXmlCache.emplace(key, result);
		return result;
	}

	std::string SmpImporter::ResolveXmlPathFromGeometry(const RE::BSGeometry* a_geometry)
	{
		if (!a_geometry)
			return {};

		// 1. Direct scene-graph extraData check (rare, kept for compatibility with non-merged meshes)
		if (std::string direct = FindSmpPhysicsXmlPath(a_geometry); !direct.empty())
			return direct;

		// 2. Parse Skyrim's armor wrapper NiNode name " (ARMA_ID)[sex]/ (ARMO_ID) [weight%]"
		for (const RE::NiAVObject* cur = a_geometry->parent; cur; cur = cur->parent) {
			if (!cur->name.empty()) {
				RE::FormID armaId = 0;
				int sex = 1;
				if (TryParseArmaNodeName(cur->name.c_str(), armaId, sex)) {
					if (const auto* arma = RE::TESForm::LookupByID<RE::TESObjectARMA>(armaId)) {
						const std::string nifPath = GetArmaModelPath(arma, sex);
						if (!nifPath.empty()) {
							if (std::string xml = ResolveXmlPathFromNif(nifPath); !xml.empty())
								return xml;
						}
					}
				}
			}
		}

		// 3. Fallback: inspect actor's BipedAnim slots (partClone ancestor match, then dynamic bone match)
		RE::Actor* ownerActor = nullptr;
		for (const RE::NiAVObject* cur = a_geometry; cur && !ownerActor; cur = cur->parent) {
			if (auto* userData = cur->GetUserData())
				ownerActor = userData->As<RE::Actor>();
		}
		if (!ownerActor)
			return {};

		auto biped = ownerActor->GetBiped(false);
		if (!biped)
			return {};

		const auto* actorBase = ownerActor->GetActorBase();
		const int sex = (actorBase && actorBase->IsFemale()) ? 1 : 0;

		for (uint32_t i = 0; i < RE::BIPED_OBJECTS::kTotal; ++i) {
			const auto& obj = biped->objects[i];
			if (!obj.partClone || !IsAncestorOrSame(obj.partClone.get(), a_geometry))
				continue;
			if (auto* ed = obj.partClone->GetExtraData<RE::NiStringExtraData>("HDT Skinned Mesh Physics Object");
				ed && ed->value && ed->value[0] != '\0') {
				return ed->value;
			}
			if (obj.addon) {
				const std::string nifPath = GetArmaModelPath(obj.addon, sex);
				if (!nifPath.empty()) {
					if (std::string xml = ResolveXmlPathFromNif(nifPath); !xml.empty())
						return xml;
				}
			}
		}

		// 4. Last resort for shapes merged directly onto skeleton: match any equipped ARMA NIF whose XML owns a bone on this geometry
		const auto* skin = a_geometry->GetGeometryRuntimeData().skinInstance.get();
		if (!skin || !skin->skinData || !skin->bones)
			return {};

		const uint32_t boneCount = skin->skinData->GetBoneCount();
		bool hasRenamed = false;
		for (uint32_t b = 0; b < boneCount; ++b) {
			if (auto* bn = skin->bones[b]; bn && !bn->name.empty() &&
				ContainsCaseInsensitive(bn->name.c_str(), "hdtSSEPhysics_AutoRename_")) {
				hasRenamed = true;
				break;
			}
		}
		if (!hasRenamed)
			return {};

		for (uint32_t i = 0; i < RE::BIPED_OBJECTS::kTotal; ++i) {
			const auto& obj = biped->objects[i];
			if (!obj.addon)
				continue;
			const std::string nifPath = GetArmaModelPath(obj.addon, sex);
			if (nifPath.empty())
				continue;
			const std::string xml = ResolveXmlPathFromNif(nifPath);
			if (xml.empty())
				continue;
			SmpXmlProfile profile{};
			if (!LoadOrImportSmpXml(xml, profile))
				continue;
			for (uint32_t b = 0; b < boneCount; ++b) {
				if (auto* bn = skin->bones[b]; bn && !bn->name.empty() &&
					MatchesAnyExactBone(bn->name.c_str(), profile.dynamicClothBones)) {
					return xml;
				}
			}
		}
		return {};
	}

	void SmpImporter::ClearDiskCache()
	{
		std::lock_guard lock(mutex);
		memoryCache.clear();
		nifXmlCache.clear();
		failedPaths.clear();
		std::error_code ec;
		const std::filesystem::path dir = std::filesystem::path("Data") / kCacheDirRelative;
		if (std::filesystem::exists(dir, ec)) {
			for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
				if (entry.is_regular_file() && ToLowerCopy(entry.path().extension().string()) == ".json")
					std::filesystem::remove(entry.path(), ec);
			}
		}
		logger::info("[ClothSimulation] Cleared SMP disk cache");
	}

	void SmpImporter::ClearMemoryCache()
	{
		std::lock_guard lock(mutex);
		memoryCache.clear();
		nifXmlCache.clear();
		failedPaths.clear();
	}

	uint32_t SmpImporter::GetCachedProfileCount() const
	{
		std::lock_guard lock(mutex);
		return static_cast<uint32_t>(memoryCache.size());
	}

	bool SmpImporter::MatchesAnyExactBone(std::string_view a_boneName, const std::vector<std::string>& a_names)
	{
		const std::string_view clean = StripSmpAutoRenamePrefix(a_boneName);
		for (const auto& n : a_names) {
			if (EqualsCaseInsensitive(clean, n))
				return true;
		}
		return false;
	}

	bool SmpImporter::TryLoadFromJsonCache(
		const std::filesystem::path& a_cachePath,
		uint64_t a_expectedSize,
		int64_t a_expectedMtime,
		SmpXmlProfile& a_outProfile) const
	{
		std::error_code ec;
		if (!std::filesystem::exists(a_cachePath, ec))
			return false;
		try {
			std::ifstream in(a_cachePath);
			if (!in.is_open())
				return false;
			nlohmann::json j = nlohmann::json::parse(in);
			if (j.value("cacheVersion", 0) != 3)
				return false;
			if (j.value("sourceSize", uint64_t(0)) != a_expectedSize ||
				j.value("sourceMtime", int64_t(0)) != a_expectedMtime) {
				return false;
			}
			a_outProfile.sourceXmlPath = j.value("sourceXml", "");
			a_outProfile.cacheJsonPath = a_cachePath.string();
			a_outProfile.displayName = j.value("displayName", a_cachePath.stem().string());
			a_outProfile.hasBodyPhysicsBones = j.value("hasBodyPhysicsBones", false);
			a_outProfile.hasVirtualGround = j.value("hasVirtualGround", false);
			a_outProfile.freeWeightThreshold = std::clamp(j.value("freeWeightThreshold", 0.05f), 0.01f, 0.90f);
			if (j.contains("dynamicClothBones") && j["dynamicClothBones"].is_array())
				a_outProfile.dynamicClothBones = j["dynamicClothBones"].get<std::vector<std::string>>();
			if (j.contains("kinematicPinBones") && j["kinematicPinBones"].is_array())
				a_outProfile.kinematicPinBones = j["kinematicPinBones"].get<std::vector<std::string>>();

			if (j.contains("material") && j["material"].is_object()) {
				const auto& m = j["material"];
				a_outProfile.material.name = m.value("name", a_outProfile.displayName);
				a_outProfile.material.stretchCompliance = m.value("stretchCompliance", 0.00001f);
				a_outProfile.material.bendCompliance = m.value("bendCompliance", 0.000015f);
				a_outProfile.material.damping = m.value("damping", 0.8f);
				a_outProfile.material.inertiaScale = m.value("inertiaScale", 0.85f);
				a_outProfile.material.dragCoeff = m.value("dragCoeff", 2.4f);
				a_outProfile.material.liftCoeff = m.value("liftCoeff", 1.8f);
				a_outProfile.material.animDrive = m.value("animDrive", 0.0f);
				a_outProfile.material.friction = m.value("friction", 0.25f);
				a_outProfile.material.gravityScale = m.value("gravityScale", 1.0f);
				a_outProfile.material.windScale = m.value("windScale", 1.0f);
				a_outProfile.material.maxDistScale = m.value("maxDistScale", 1.80f);
				a_outProfile.material.tetherSlack = m.value("tetherSlack", 0.08f);
				a_outProfile.material.backstopStrength = m.value("backstopStrength", 0.0f);
				a_outProfile.material.doubleShellCoupling = m.value("doubleShellCoupling", true);
			}
			return true;
		} catch (const std::exception&) {
			return false;
		}
	}

	bool SmpImporter::WriteJsonCache(
		const std::filesystem::path& a_cachePath,
		uint64_t a_sourceSize,
		int64_t a_sourceMtime,
		const SmpXmlProfile& a_profile) const
	{
		try {
			std::error_code ec;
			std::filesystem::create_directories(a_cachePath.parent_path(), ec);
			nlohmann::json j = {
				{ "cacheVersion", 3 },
				{ "sourceXml", a_profile.sourceXmlPath },
				{ "sourceSize", a_sourceSize },
				{ "sourceMtime", a_sourceMtime },
				{ "displayName", a_profile.displayName },
				{ "hasBodyPhysicsBones", a_profile.hasBodyPhysicsBones },
				{ "hasVirtualGround", a_profile.hasVirtualGround },
				{ "freeWeightThreshold", a_profile.freeWeightThreshold },
				{ "dynamicClothBones", a_profile.dynamicClothBones },
				{ "kinematicPinBones", a_profile.kinematicPinBones },
				{ "material", {
								  { "name", a_profile.material.name },
								  { "stretchCompliance", a_profile.material.stretchCompliance },
								  { "bendCompliance", a_profile.material.bendCompliance },
								  { "damping", a_profile.material.damping },
								  { "inertiaScale", a_profile.material.inertiaScale },
								  { "dragCoeff", a_profile.material.dragCoeff },
								  { "liftCoeff", a_profile.material.liftCoeff },
								  { "animDrive", a_profile.material.animDrive },
								  { "friction", a_profile.material.friction },
								  { "gravityScale", a_profile.material.gravityScale },
								  { "windScale", a_profile.material.windScale },
								  { "maxDistScale", a_profile.material.maxDistScale },
								  { "tetherSlack", a_profile.material.tetherSlack },
								  { "backstopStrength", a_profile.material.backstopStrength },
								  { "doubleShellCoupling", a_profile.material.doubleShellCoupling },
							  } }
			};
			std::ofstream out(a_cachePath, std::ios::binary | std::ios::trunc);
			if (!out.is_open())
				return false;
			out << j.dump(2);
			return true;
		} catch (const std::exception&) {
			return false;
		}
	}

	bool SmpImporter::ParseSmpXmlFile(
		const std::filesystem::path& a_fullXmlPath,
		const std::string& a_sourceXmlRelPath,
		SmpXmlProfile& a_outProfile) const
	{
		std::ifstream in(a_fullXmlPath, std::ios::binary);
		if (!in.is_open())
			return false;
		std::ostringstream ss;
		ss << in.rdbuf();
		const std::string xml = StripXmlComments(ss.str());

		BoneDefaults curDef{};
		std::unordered_set<std::string> seenDyn;
		std::unordered_set<std::string> seenKin;

		double sumMass = 0.0;
		double sumInertia = 0.0;
		double sumLinDamp = 0.0;
		double sumAngDamp = 0.0;
		double sumFriction = 0.0;
		double sumGravity = 0.0;
		uint32_t dynStatCount = 0;

		double sumAngRange = 0.0;
		double sumAngStiff = 0.0;
		double sumLinStiff = 0.0;
		uint32_t conCount = 0;
		uint32_t linStiffCount = 0;

		double sumWtThresh = 0.0;
		uint32_t wtCount = 0;

		bool hasBodyPhysics = false;
		bool hasVirtualGround = false;

		size_t pos = 0;
		while (pos < xml.size()) {
			const size_t lt = xml.find('<', pos);
			if (lt == std::string::npos)
				break;
			const size_t gt = xml.find('>', lt + 1);
			if (gt == std::string::npos)
				break;

			const std::string_view tag = std::string_view(xml).substr(lt, gt - lt + 1);
			pos = gt + 1;

			if (tag.starts_with("<?") || tag.starts_with("</"))
				continue;

			const bool selfClosing = tag.size() >= 2 && tag[tag.size() - 2] == '/';

			auto findBlockEnd = [&](std::string_view tagName) -> std::string_view {
				if (selfClosing)
					return {};
				const std::string closeTok = "</" + std::string(tagName) + ">";
				const size_t endPos = xml.find(closeTok, pos);
				if (endPos == std::string::npos)
					return {};
				const std::string_view body = std::string_view(xml).substr(pos, endPos - pos);
				pos = endPos + closeTok.size();
				return body;
			};

			if (tag.starts_with("<bone-default>") || tag.starts_with("<bone-default ")) {
				const std::string_view body = findBlockEnd("bone-default");
				ApplyBoneParams(body, curDef);
			} else if (tag.starts_with("<bone ")) {
				std::string boneName;
				ExtractXmlAttr(tag, "name", boneName);
				BoneDefaults boneParams = curDef;
				if (!selfClosing) {
					const std::string_view body = findBlockEnd("bone");
					ApplyBoneParams(body, boneParams);
				}
				if (boneName.empty())
					continue;
				const bool isBodyKeyword = IsBodyPhysicsBoneKeyword(boneName);
				const bool isDynamicBody = (boneParams.mass > 0.0f) && (isBodyKeyword || boneParams.gravityFactor < 0.15f);
				if (isDynamicBody) {
					hasBodyPhysics = true;
					continue;
				}
				const std::string lowerName = ToLowerCopy(boneName);
				if (isBodyKeyword) {
					// Zero-mass body bone (e.g. NPC L Butt, NPC Belly) used only as a kinematic collider proxy
					if (seenKin.insert(lowerName).second)
						a_outProfile.kinematicPinBones.push_back(boneName);
					continue;
				}
				if (boneParams.mass > 0.0f) {
					if (seenDyn.insert(lowerName).second)
						a_outProfile.dynamicClothBones.push_back(boneName);
					sumMass += std::clamp(boneParams.mass, 0.01f, 50.0f);
					sumInertia += std::clamp(boneParams.inertiaAvg, 0.05f, 500.0f);
					sumLinDamp += std::clamp(boneParams.linearDamping, 0.0f, 0.995f);
					sumAngDamp += std::clamp(boneParams.angularDamping, 0.0f, 0.995f);
					sumFriction += std::clamp(boneParams.friction, 0.0f, 1.0f);
					sumGravity += std::clamp(boneParams.gravityFactor, 0.20f, 1.80f);
					++dynStatCount;
				} else {
					if (seenKin.insert(lowerName).second)
						a_outProfile.kinematicPinBones.push_back(boneName);
				}
			} else if (tag.starts_with("<generic-constraint-default>") || tag.starts_with("<generic-constraint-default ") ||
			           tag.starts_with("<generic-constraint ")) {
				const bool isDefault = tag.starts_with("<generic-constraint-default");
				const std::string_view body = findBlockEnd(isDefault ? "generic-constraint-default" : "generic-constraint");
				float3 angLo{ 0.0f, 0.0f, 0.0f };
				float3 angHi{ 0.0f, 0.0f, 0.0f };
				float3 angStiff{ 0.0f, 0.0f, 0.0f };
				float3 linStiff{ 0.0f, 0.0f, 0.0f };
				const bool hasLo = ParseVec3TagAttrs(body, "angularLowerLimit", angLo);
				const bool hasHi = ParseVec3TagAttrs(body, "angularUpperLimit", angHi);
				ParseVec3TagAttrs(body, "angularStiffness", angStiff);
				if (ParseVec3TagAttrs(body, "linearStiffness", linStiff)) {
					sumLinStiff += (std::abs(linStiff.x) + std::abs(linStiff.y) + std::abs(linStiff.z)) / 3.0f;
					++linStiffCount;
				}
				if (hasLo && hasHi) {
					const float rangeX = std::max(0.0f, angHi.x - angLo.x);
					const float rangeY = std::max(0.0f, angHi.y - angLo.y);
					const float rangeZ = std::max(0.0f, angHi.z - angLo.z);
					const float avgRange = (rangeX + rangeY + rangeZ) / 3.0f;
					// Ignore unconstrained cross-links (+/-5 rad) when estimating bend stiffness
					if (avgRange > 0.01f && avgRange < 3.0f) {
						sumAngRange += avgRange;
						sumAngStiff += (std::abs(angStiff.x) + std::abs(angStiff.y) + std::abs(angStiff.z)) / 3.0f;
						++conCount;
					}
				}
			} else if (tag.starts_with("<per-triangle-shape ") || tag.starts_with("<per-vertex-shape ")) {
				const bool isTri = tag.starts_with("<per-triangle-shape ");
				std::string shapeName;
				ExtractXmlAttr(tag, "name", shapeName);
				if (ContainsCaseInsensitive(shapeName, "ground"))
					hasVirtualGround = true;
				const std::string_view body = findBlockEnd(isTri ? "per-triangle-shape" : "per-vertex-shape");
				if (ContainsCaseInsensitive(body, "<tag>ground</tag>"))
					hasVirtualGround = true;
				// Extract cloth <weight-threshold bone="..."> values (ignoring 1.0 body pin thresholds)
				size_t wpos = 0;
				while (wpos < body.size()) {
					const size_t wtOpen = body.find("<weight-threshold", wpos);
					if (wtOpen == std::string_view::npos)
						break;
					const size_t wtGt = body.find('>', wtOpen);
					const size_t wtClose = body.find("</weight-threshold>", wtGt == std::string_view::npos ? wtOpen : wtGt);
					if (wtGt == std::string_view::npos || wtClose == std::string_view::npos)
						break;
					try {
						const float val = std::stof(std::string(body.substr(wtGt + 1, wtClose - wtGt - 1)));
						if (val > 0.02f && val < 0.85f) {
							sumWtThresh += val;
							++wtCount;
						}
					} catch (...) {
					}
					wpos = wtClose + 19;
				}
			}
		}

		if (a_outProfile.dynamicClothBones.empty()) {
			logger::debug("[ClothSimulation] SMP XML '{}' had no dynamic cloth bones (kin={}, body={})",
				a_sourceXmlRelPath, a_outProfile.kinematicPinBones.size(), hasBodyPhysics);
			return false;
		}

		a_outProfile.sourceXmlPath = a_sourceXmlRelPath;
		a_outProfile.displayName = "SMP: " + a_fullXmlPath.stem().string();
		a_outProfile.hasBodyPhysicsBones = hasBodyPhysics;
		a_outProfile.hasVirtualGround = hasVirtualGround;
		a_outProfile.freeWeightThreshold = wtCount > 0 ? std::clamp(static_cast<float>(sumWtThresh / wtCount), 0.05f, 0.35f) : 0.05f;

		MaterialPreset mat{};
		mat.name = "smp_" + ToLowerCopy(a_fullXmlPath.stem().string());

		// Grounded heaviness & stiffness mapping calibrated for Skyrim SMP XMLs so outfits don't default to hypersensitive silk
		const float avgMass = dynStatCount > 0 ? static_cast<float>(sumMass / dynStatCount) : 1.0f;
		const float avgInertia = dynStatCount > 0 ? static_cast<float>(sumInertia / dynStatCount) : 10.0f;
		const float avgLinDamp = dynStatCount > 0 ? std::clamp(static_cast<float>(sumLinDamp / dynStatCount), 0.0f, 0.995f) : 0.72f;
		const float avgAngDamp = dynStatCount > 0 ? std::clamp(static_cast<float>(sumAngDamp / dynStatCount), 0.0f, 0.995f) : 0.72f;
		const float avgFriction = dynStatCount > 0 ? std::clamp(static_cast<float>(sumFriction / dynStatCount), 0.0f, 1.0f) : 0.35f;
		const float avgGrav = dynStatCount > 0 ? std::clamp(static_cast<float>(sumGravity / dynStatCount), 0.45f, 1.40f) : 1.0f;
		const float avgRange = conCount > 0 ? static_cast<float>(sumAngRange / conCount) : 0.55f;
		const float avgAngStiff = conCount > 0 ? static_cast<float>(sumAngStiff / conCount) : 0.0f;
		const float avgLinStiff = linStiffCount > 0 ? static_cast<float>(sumLinStiff / linStiffCount) : 0.0f;

		const float dampFactor = std::clamp(0.6f * avgLinDamp + 0.4f * avgAngDamp, 0.0f, 1.0f);
		const float inertiaFactor = std::clamp((std::log10(std::max(avgInertia, 1.0f)) - 0.3f) / 1.9f, 0.0f, 1.0f);
		const float massFactor = std::clamp((std::log10(std::max(avgMass, 0.1f)) + 0.5f) / 1.5f, 0.0f, 1.0f);
		const float rangeStiff = std::clamp(1.0f - (avgRange - 0.12f) / 1.15f, 0.0f, 1.0f);
		const float springStiff = std::clamp((avgAngStiff * 0.015f) + (avgLinStiff * 0.0005f), 0.0f, 1.0f);

		float heaviness = std::clamp(0.45f * dampFactor + 0.35f * inertiaFactor + 0.20f * massFactor, 0.0f, 1.0f);
		float stiffness = std::clamp(0.55f * rangeStiff + 0.25f * inertiaFactor + 0.20f * springStiff, 0.0f, 1.0f);

		// Subtle filename/path material cue tiebreaker (user can always fine-tune live in Per-Mesh Config UI)
		const std::string lowerPath = ToLowerCopy(a_sourceXmlRelPath);
		const bool heavyCue = ContainsCaseInsensitive(lowerPath, "leather") ||
		                      ContainsCaseInsensitive(lowerPath, "armor") ||
		                      ContainsCaseInsensitive(lowerPath, "armour") ||
		                      ContainsCaseInsensitive(lowerPath, "cloak") ||
		                      ContainsCaseInsensitive(lowerPath, "cape") ||
		                      ContainsCaseInsensitive(lowerPath, "coat") ||
		                      ContainsCaseInsensitive(lowerPath, "plate") ||
		                      ContainsCaseInsensitive(lowerPath, "tasset") ||
		                      ContainsCaseInsensitive(lowerPath, "belt") ||
		                      ContainsCaseInsensitive(lowerPath, "wool");
		const bool lightCue = ContainsCaseInsensitive(lowerPath, "silk") ||
		                      ContainsCaseInsensitive(lowerPath, "veil") ||
		                      ContainsCaseInsensitive(lowerPath, "ribbon") ||
		                      ContainsCaseInsensitive(lowerPath, "lace") ||
		                      ContainsCaseInsensitive(lowerPath, "chiffon") ||
		                      ContainsCaseInsensitive(lowerPath, "tassel") ||
		                      ContainsCaseInsensitive(lowerPath, "ear");
		if (heavyCue && !lightCue) {
			heaviness = std::clamp(heaviness + 0.18f, 0.0f, 1.0f);
			stiffness = std::clamp(stiffness + 0.15f, 0.0f, 1.0f);
		} else if (lightCue && !heavyCue) {
			heaviness = std::clamp(heaviness - 0.18f, 0.0f, 1.0f);
			stiffness = std::clamp(stiffness - 0.12f, 0.0f, 1.0f);
		}

		mat.damping = std::lerp(1.15f, 4.20f, heaviness);
		mat.dragCoeff = std::lerp(1.30f, 0.55f, heaviness);
		mat.liftCoeff = std::lerp(0.85f, 0.25f, heaviness);
		mat.windScale = std::lerp(0.65f, 0.22f, heaviness);
		mat.inertiaScale = std::lerp(0.75f, 0.45f, heaviness);
		mat.bendCompliance = std::lerp(0.000080f, 0.000004f, stiffness);
		mat.animDrive = std::clamp(std::lerp(0.4f, 6.5f, stiffness * stiffness) + std::clamp(avgAngStiff * 0.06f, 0.0f, 4.0f), 0.0f, 12.0f);
		mat.maxDistScale = std::lerp(1.45f, 0.85f, stiffness);
		mat.friction = std::clamp(std::max(avgFriction, std::lerp(0.15f, 0.55f, heaviness)), 0.10f, 0.85f);
		mat.gravityScale = avgGrav;
		a_outProfile.material = std::move(mat);
		return true;
	}

	bool SmpImporter::LoadOrImportSmpXml(const std::string& a_xmlRelPath, SmpXmlProfile& a_outProfile)
	{
		const std::string normRel = NormalizeRelPath(a_xmlRelPath);
		if (normRel.empty())
			return false;

		const std::string key = ToLowerCopy(normRel);
		{
			std::lock_guard lock(mutex);
			if (auto it = memoryCache.find(key); it != memoryCache.end()) {
				a_outProfile = it->second;
				return true;
			}
			if (failedPaths.contains(key))
				return false;
		}

		EnsureEmptyXmlExists();

		const std::filesystem::path fullPath = std::filesystem::path("Data") / normRel;
		std::error_code ec;
		if (!std::filesystem::exists(fullPath, ec)) {
			logger::warn("[ClothSimulation] SMP XML not found on disk: '{}' (resolved '{}')", a_xmlRelPath, fullPath.string());
			std::lock_guard lock(mutex);
			failedPaths.insert(key);
			return false;
		}

		const uint64_t fileSize = static_cast<uint64_t>(std::filesystem::file_size(fullPath, ec));
		const auto mtime = std::filesystem::last_write_time(fullPath, ec).time_since_epoch().count();
		const int64_t fileMtime = static_cast<int64_t>(mtime);

		const std::string cacheName = fmt::format("{}_{:016x}.json", fullPath.stem().string(), Fnv1a64(key));
		const std::filesystem::path cachePath = std::filesystem::path("Data") / kCacheDirRelative / cacheName;

		SmpXmlProfile profile{};
		if (TryLoadFromJsonCache(cachePath, fileSize, fileMtime, profile)) {
			profile.sourceXmlPath = a_xmlRelPath;
			std::lock_guard lock(mutex);
			memoryCache.emplace(key, profile);
			a_outProfile = std::move(profile);
			logger::info("[ClothSimulation] Loaded cached SMP profile '{}' ({} dynamic, {} kinematic bones)",
				cachePath.string(), a_outProfile.dynamicClothBones.size(), a_outProfile.kinematicPinBones.size());
			return !a_outProfile.dynamicClothBones.empty();
		}

		if (!ParseSmpXmlFile(fullPath, a_xmlRelPath, profile)) {
			logger::warn("[ClothSimulation] Failed to parse dynamic cloth bones from SMP XML '{}'", fullPath.string());
			std::lock_guard lock(mutex);
			failedPaths.insert(key);
			return false;
		}

		profile.cacheJsonPath = cachePath.string();
		WriteJsonCache(cachePath, fileSize, fileMtime, profile);

		logger::info("[ClothSimulation] Imported SMP XML '{}' -> '{}' ({} dynamic, {} kinematic, body={}, wt={:.2f}, damp={:.2f}, bend={:.4f}, grav={:.2f})",
			a_xmlRelPath, cachePath.string(),
			profile.dynamicClothBones.size(), profile.kinematicPinBones.size(),
			profile.hasBodyPhysicsBones, profile.freeWeightThreshold,
			profile.material.damping, profile.material.bendCompliance, profile.material.gravityScale);

		std::lock_guard lock(mutex);
		memoryCache.emplace(key, profile);
		a_outProfile = std::move(profile);
		return true;
	}

	// =========================================================================
	// SmpHandoffManager
	// =========================================================================
	SmpHandoffManager::~SmpHandoffManager()
	{
		if (meshOwnerRegistered && fsmpInterfaceRaw && meshOwnerRaw) {
			auto* iface = static_cast<FsmpAbi::PluginInterfacePrefix*>(fsmpInterfaceRaw);
			iface->removeMeshOwner(static_cast<FsmpAbi::IMeshOwner*>(meshOwnerRaw));
		}
		delete static_cast<FsmpAbi::ClothMeshOwner*>(meshOwnerRaw);
		meshOwnerRaw = nullptr;
		meshOwnerRegistered = false;
	}

	bool SmpHandoffManager::IsFsmpDetected() const
	{
		return GetModuleHandleW(L"hdtSMP64.dll") != nullptr;
	}

	void SmpHandoffManager::OnFsmpMessage(SKSE::MessagingInterface::Message* a_msg)
	{
		if (!a_msg || a_msg->type != 0 || !a_msg->data)  // MSG_STARTUP = 0
			return;

		fsmpInterfaceRaw = a_msg->data;
		auto* iface = static_cast<FsmpAbi::PluginInterfacePrefix*>(fsmpInterfaceRaw);
		const auto& ver = iface->getVersionInfo().interfaceVersion;
		logger::info("[ClothSimulation] Received FSMP MSG_STARTUP (interface v{}.{}.{})", ver.major, ver.minor, ver.patch);

		if (ver.major == 2 && ver.minor >= 1 && !meshOwnerRegistered) {
			if (!meshOwnerRaw)
				meshOwnerRaw = new FsmpAbi::ClothMeshOwner(importer, &takeoverEnabled);
			FsmpAbi::MeshOwnerInfo info{};
			info.name = "CommunityShaders::ClothSimulation";
			info.priority = 100;
			iface->addMeshOwner(static_cast<FsmpAbi::IMeshOwner*>(meshOwnerRaw), info);
			meshOwnerRegistered = true;
			logger::info("[ClothSimulation] Registered FSMP v2.1+ IMeshOwner takeover bridge");
		} else {
			logger::info("[ClothSimulation] FSMP v{}.{}.{} predates IMeshOwner (v2.1.0+); using DynamicHDT SwapPhysicsFile/TogglePhysics bridge",
				ver.major, ver.minor, ver.patch);
		}
	}

	void SmpHandoffManager::DisableSmpForActorXml(
		RE::FormID a_actorFormId,
		const std::string& a_originalXmlPath,
		const std::vector<std::string>& a_runtimeBoneNames,
		bool a_hasBodyPhysicsBones)
	{
		if (!takeoverEnabled || a_actorFormId == 0 || a_originalXmlPath.empty() || !IsFsmpDetected())
			return;

		if (importer)
			importer->EnsureEmptyXmlExists();

		const std::string entryKey = fmt::format("{:08X}:{}", a_actorFormId, ToLowerCopy(a_originalXmlPath));
		bool needSwap = false;
		std::vector<std::string> bonesToFreeze;

		{
			std::lock_guard lock(mutex);
			auto& entry = disabledEntries[entryKey];
			entry.actorFormId = a_actorFormId;
			entry.originalXmlPath = a_originalXmlPath;
			if (!a_hasBodyPhysicsBones && !entry.swappedFile) {
				entry.swappedFile = true;
				needSwap = true;
			}
			for (const auto& bn : a_runtimeBoneNames) {
				if (entry.boneNameSet.insert(ToLowerCopy(bn)).second) {
					entry.boneNames.push_back(bn);
					bonesToFreeze.push_back(bn);
				}
			}
		}

		if (!needSwap && bonesToFreeze.empty())
			return;

		if (!std::filesystem::exists("Data/Scripts/DynamicHDT.pex"))
			return;

		if (auto* tasks = SKSE::GetTaskInterface()) {
			tasks->AddTask([a_actorFormId, a_originalXmlPath, needSwap, bonesToFreeze = std::move(bonesToFreeze)]() {
				auto* actor = RE::TESForm::LookupByID<RE::Actor>(a_actorFormId);
				auto* vm = RE::BSScript::Internal::VirtualMachine::GetSingleton();
				if (!actor || !vm)
					return;

				RE::BSTSmartPointer<RE::BSScript::IStackCallbackFunctor> callback;

				if (needSwap) {
					RE::BSFixedString oldPath(a_originalXmlPath.c_str());
					RE::BSFixedString newPath(SmpImporter::kEmptyXmlRelative);
					bool persist = false;
					bool verbose = false;
					auto* args = RE::MakeFunctionArguments(std::move(actor), std::move(oldPath), std::move(newPath), std::move(persist), std::move(verbose));
					vm->DispatchStaticCall("DynamicHDT", "SwapPhysicsFile", args, callback);
					delete args;
				}

				if (!bonesToFreeze.empty()) {
					std::vector<RE::BSFixedString> boneArr;
					boneArr.reserve(bonesToFreeze.size());
					for (const auto& bn : bonesToFreeze)
						boneArr.emplace_back(bn.c_str());
					bool enable = false;
					auto* args = RE::MakeFunctionArguments(std::move(actor), std::move(boneArr), std::move(enable));
					vm->DispatchStaticCall("DynamicHDT", "TogglePhysics", args, callback);
					delete args;
				}

				logger::info("[ClothSimulation] Disabled FSMP CPU physics for actor {:08X} xml='{}' (swap={}, frozenBones={})",
					a_actorFormId, a_originalXmlPath, needSwap, bonesToFreeze.size());
			});
		}
	}

	void SmpHandoffManager::RestoreAllSmpPhysics()
	{
		std::vector<DisabledEntry> snapshot;
		{
			std::lock_guard lock(mutex);
			snapshot.reserve(disabledEntries.size());
			for (auto& [k, v] : disabledEntries)
				snapshot.push_back(std::move(v));
			disabledEntries.clear();
		}

		if (snapshot.empty())
			return;

		if (auto* tasks = SKSE::GetTaskInterface()) {
			tasks->AddTask([snapshot = std::move(snapshot), fsmpRaw = fsmpInterfaceRaw, usingOwner = meshOwnerRegistered]() {
				auto* vm = RE::BSScript::Internal::VirtualMachine::GetSingleton();
				const bool hasDynamicHdt = std::filesystem::exists("Data/Scripts/DynamicHDT.pex");
				std::unordered_set<RE::FormID> actorsToReset;

				for (const auto& entry : snapshot) {
					auto* actor = RE::TESForm::LookupByID<RE::Actor>(entry.actorFormId);
					if (!actor)
						continue;
					actorsToReset.insert(entry.actorFormId);

					if (vm && hasDynamicHdt) {
						RE::BSTSmartPointer<RE::BSScript::IStackCallbackFunctor> callback;
						if (entry.swappedFile) {
							RE::BSFixedString oldPath(SmpImporter::kEmptyXmlRelative);
							RE::BSFixedString origPath(entry.originalXmlPath.c_str());
							bool persist = false;
							bool verbose = false;
							auto* args = RE::MakeFunctionArguments(std::move(actor), std::move(oldPath), std::move(origPath), std::move(persist), std::move(verbose));
							vm->DispatchStaticCall("DynamicHDT", "SwapPhysicsFile", args, callback);
							delete args;
						}
						if (!entry.boneNames.empty()) {
							std::vector<RE::BSFixedString> boneArr;
							boneArr.reserve(entry.boneNames.size());
							for (const auto& bn : entry.boneNames)
								boneArr.emplace_back(bn.c_str());
							bool enable = true;
							auto* args = RE::MakeFunctionArguments(std::move(actor), std::move(boneArr), std::move(enable));
							vm->DispatchStaticCall("DynamicHDT", "TogglePhysics", args, callback);
							delete args;
						}
					}
				}

				for (RE::FormID fid : actorsToReset) {
					auto* actor = RE::TESForm::LookupByID<RE::Actor>(fid);
					if (!actor)
						continue;
					if (usingOwner && fsmpRaw) {
						static_cast<FsmpAbi::PluginInterfacePrefix*>(fsmpRaw)->reloadActorPhysics(actor);
					} else if (vm && hasDynamicHdt) {
						RE::BSTSmartPointer<RE::BSScript::IStackCallbackFunctor> callback;
						bool full = false;
						auto* args = RE::MakeFunctionArguments(std::move(actor), std::move(full));
						vm->DispatchStaticCall("DynamicHDT", "ResetPhysics", args, callback);
						delete args;
					}
				}
				logger::info("[ClothSimulation] Restored FSMP CPU physics for {} XML entry(ies)", snapshot.size());
			});
		}
	}

	void SmpHandoffManager::ResetTrackedState()
	{
		std::lock_guard lock(mutex);
		disabledEntries.clear();
	}

	uint32_t SmpHandoffManager::GetDisabledEntryCount() const
	{
		std::lock_guard lock(mutex);
		return static_cast<uint32_t>(disabledEntries.size());
	}

	uint32_t SmpHandoffManager::GetFrozenBoneCount() const
	{
		std::lock_guard lock(mutex);
		uint32_t total = 0;
		for (const auto& [k, v] : disabledEntries)
			total += static_cast<uint32_t>(v.boneNames.size());
		return total;
	}
}
