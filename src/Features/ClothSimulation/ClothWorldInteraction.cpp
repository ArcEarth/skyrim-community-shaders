#include "ClothWorldInteraction.h"

#include "../WetnessEffects.h"
#include "Globals.h"
#include "Utils/Game.h"

#include <RE/A/Actor.h>
#include <RE/A/ActorState.h>
#include <RE/B/BGSProjectile.h>
#include <RE/B/BSAtomic.h>
#include <RE/B/bhkPickData.h>
#include <RE/C/CollisionLayers.h>
#include <RE/H/hkpCollidable.h>
#include <RE/P/ProcessLists.h>
#include <RE/P/Projectile.h>
#include <RE/S/Sky.h>
#include <RE/T/TES.h>
#include <RE/T/TESHavokUtilities.h>
#include <RE/T/TESObjectCELL.h>
#include <RE/T/TESWeather.h>

#include <algorithm>
#include <cmath>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
#include <xmmintrin.h>

namespace ClothSim
{
	namespace
	{
		constexpr float kSkyrimToHavok = 0.0142875f;
		constexpr float kNearbyActorMaxDist = 160.0f;
		constexpr float kWorldLodFullDist = 600.0f;
		constexpr float kEnvCacheMaxAge = 0.25f;
		constexpr float kEnvCacheMaxMoveSq = 1.5f * 1.5f;
		constexpr float kEnvCacheMinFwdDot = 0.996f;
		constexpr size_t kMaxEnvCacheEntries = 256;
		constexpr size_t kMaxWetnessEntries = 256;
		constexpr size_t kMaxNearbyActors = 2;
		constexpr size_t kMaxTimedImpulses = 16;

		struct TimedImpulse
		{
			RE::NiPoint3 worldPos{};
			RE::NiPoint3 dir{};
			float radius = 180.0f;
			float peakStrength = 1200.0f;
			float age = 0.0f;
			float duration = 0.35f;
		};

		struct ActiveForceSample
		{
			RE::NiPoint3 worldPos{};
			RE::NiPoint3 dir{};
			float radius = 180.0f;
			float strength = 1200.0f;
		};

		struct CachedEnvState
		{
			RE::NiPoint3 lastPelvisPos{};
			RE::NiPoint3 lastRootFwd{ 0.0f, 1.0f, 0.0f };
			RE::SIT_SLEEP_STATE lastSitState = RE::SIT_SLEEP_STATE::kNormal;
			float4 envPlanes[kMaxEnvPlanes]{};
			EnvPlaneDebugMeta envDebug[kMaxEnvPlanes]{};
			uint32_t envCount = 0;
			bool sheltered = false;
			float cacheAge = 999.0f;
		};

		struct ActorWetnessState
		{
			float wetness = 0.0f;
			uint8_t source = 0;
		};

		std::mutex g_impulseMutex;
		std::vector<TimedImpulse> g_timedImpulses;
		std::vector<ActiveForceSample> g_frameForces;
		float g_frameRain = 0.0f;
		float g_frameWeatherWetness = 0.0f;
		bool g_frameInterior = false;
		float g_worldClock = 0.0f;

		std::unordered_map<RE::FormID, CachedEnvState> g_envCache;
		std::unordered_map<RE::FormID, ActorWetnessState> g_wetnessCache;

		RE::NiPoint3 RotateVec(const RE::NiMatrix3& a_mat, const RE::NiPoint3& a_v)
		{
			const auto& m = a_mat.entry;
			return {
				m[0][0] * a_v.x + m[0][1] * a_v.y + m[0][2] * a_v.z,
				m[1][0] * a_v.x + m[1][1] * a_v.y + m[1][2] * a_v.z,
				m[2][0] * a_v.x + m[2][1] * a_v.y + m[2][2] * a_v.z
			};
		}

		float DotVec(const RE::NiPoint3& a, const RE::NiPoint3& b)
		{
			return a.x * b.x + a.y * b.y + a.z * b.z;
		}

		bool TryNormalize(RE::NiPoint3& v)
		{
			const float lenSq = DotVec(v, v);
			if (lenSq < 1e-6f)
				return false;
			const float inv = 1.0f / std::sqrt(lenSq);
			v.x *= inv;
			v.y *= inv;
			v.z *= inv;
			return true;
		}

		void AppendExternalCapsule(
			ColliderRigState& a_ioState,
			const RE::NiPoint3& a_p0Local,
			float a_r0,
			const RE::NiPoint3& a_p1Local,
			float a_r1,
			const char* a_label)
		{
			if (a_ioState.capsuleCount >= kMaxBodyCapsules)
				return;
			const uint32_t idx = a_ioState.capsuleCount++;
			a_ioState.capsules[idx].P0Radius0 = float4(a_p0Local.x, a_p0Local.y, a_p0Local.z, std::max(a_r0, 0.25f));
			a_ioState.capsules[idx].P1Radius1 = float4(a_p1Local.x, a_p1Local.y, a_p1Local.z, std::max(a_r1, 0.25f));
			a_ioState.debugMeta[idx].label = a_label;
			a_ioState.debugMeta[idx].group = ColliderGroup::External;
		}

		RE::NiAVObject* FindVisibleChild(RE::NiAVObject* a_node)
		{
			auto* niNode = a_node ? a_node->AsNode() : nullptr;
			if (!niNode)
				return nullptr;
			for (const auto& child : niNode->GetChildren()) {
				if (child && !child->GetAppCulled())
					return child.get();
			}
			return nullptr;
		}

		void AppendMountCapsules(
			RE::Actor* a_mount,
			const RE::NiTransform& a_invRootWorld,
			float a_scale,
			ColliderRigState& a_ioState)
		{
			if (!a_mount)
				return;
			auto* mount3D = a_mount->Get3D(false);
			auto* mountNode = mount3D ? mount3D->AsNode() : nullptr;
			if (!mountNode)
				return;

			auto find = [&](const char* a_name) -> RE::NiAVObject* {
				return mountNode->GetObjectByName(RE::BSFixedString(a_name));
			};

			auto* pelvis = find("NPC Pelvis [Pelv]");
			auto* spine = find("NPC Spine [Spn0]");
			auto* spine1 = find("NPC Spine1 [Spn1]");
			auto* spine2 = find("NPC Spine2 [Spn2]");
			auto* neck1 = find("NPC Neck1");
			auto* neck2 = find("NPC Neck2");
			auto* head = find("NPC Head [Head]");

			uint32_t added = 0;
			auto addBoneCap = [&](RE::NiAVObject* a_b0, RE::NiAVObject* a_b1, float a_r0, float a_r1, const char* a_label) {
				if (!a_b0 || !a_b1)
					return;
				const RE::NiPoint3 p0 = a_invRootWorld * a_b0->world.translate;
				const RE::NiPoint3 p1 = a_invRootWorld * a_b1->world.translate;
				AppendExternalCapsule(a_ioState, p0, a_r0 * a_scale, p1, a_r1 * a_scale, a_label);
				++added;
			};

			addBoneCap(pelvis, spine, 16.5f, 15.5f, "Mount Rear");
			addBoneCap(spine, spine1 ? spine1 : spine2, 15.5f, 16.0f, "Mount Back");
			addBoneCap(spine1 ? spine1 : spine, spine2 ? spine2 : neck1, 16.0f, 17.5f, "Mount Chest");
			addBoneCap(neck1 ? neck1 : spine2, head ? head : neck2, 11.5f, 8.5f, "Mount Neck");

			// Fallback for non-standard creature mounts (e.g. modded creatures with custom bone names)
			if (added == 0 && mount3D->worldBound.radius > 10.0f) {
				const RE::NiPoint3 centerLocal = a_invRootWorld * mount3D->worldBound.center;
				const float r = std::clamp(mount3D->worldBound.radius * 0.45f, 12.0f, 26.0f);
				AppendExternalCapsule(a_ioState, centerLocal, r * a_scale, centerLocal, r * a_scale, "Mount Body");
			}
		}

		void AppendNearbyActorCapsules(
			RE::Actor* a_owner,
			RE::Actor* a_mount,
			const RE::NiTransform& a_invRootWorld,
			float a_scale,
			ColliderRigState& a_ioState)
		{
			auto* procLists = RE::ProcessLists::GetSingleton();  // engine-read: game thread ShadingFieldCapture
			if (!procLists || !a_owner)
				return;

			const RE::NiPoint3 ownerPos = a_owner->GetPosition();
			struct NearbyCandidate
			{
				RE::Actor* actor = nullptr;
				float distSq = 0.0f;
			};
			std::vector<NearbyCandidate> candidates;
			const float maxDistSq = kNearbyActorMaxDist * kNearbyActorMaxDist;

			for (const auto& handle : procLists->highActorHandles) {
				auto actorPtr = handle.get();
				RE::Actor* npc = actorPtr.get();
				if (!npc || npc == a_owner || npc == a_mount)
					continue;
				if (npc->IsDead() || !npc->Get3D(false))
					continue;
				const float distSq = ownerPos.GetSquaredDistance(npc->GetPosition());
				if (distSq <= maxDistSq)
					candidates.push_back({ npc, distSq });
			}

			if (candidates.empty())
				return;

			std::sort(candidates.begin(), candidates.end(), [](const NearbyCandidate& a, const NearbyCandidate& b) {
				return a.distSq < b.distSq;
			});

			const size_t count = std::min(candidates.size(), kMaxNearbyActors);
			for (size_t i = 0; i < count; ++i) {
				if (a_ioState.capsuleCount >= kMaxBodyCapsules)
					break;
				auto* npc3D = candidates[i].actor->Get3D(false);
				auto* npcNode = npc3D ? npc3D->AsNode() : nullptr;
				if (!npcNode)
					continue;

				auto find = [&](const char* a_name) -> RE::NiAVObject* {
					return npcNode->GetObjectByName(RE::BSFixedString(a_name));
				};

				auto* pelvis = find("NPC Pelvis [Pelv]");
				auto* spine2 = find("NPC Spine2 [Spn2]");
				auto* lUar = find("NPC L UpperArm [LUar]");
				auto* rUar = find("NPC R UpperArm [RUar]");
				auto* lLar = find("NPC L Forearm [LLar]");
				auto* rLar = find("NPC R Forearm [RLar]");
				auto* weaponNode = find("WEAPON");

				if (pelvis && spine2) {
					AppendExternalCapsule(a_ioState,
						a_invRootWorld * pelvis->world.translate, 12.0f * a_scale,
						a_invRootWorld * spine2->world.translate, 11.5f * a_scale,
						"NPC Torso");
				}
				if (lUar && rUar) {
					AppendExternalCapsule(a_ioState,
						a_invRootWorld * lUar->world.translate, 7.5f * a_scale,
						a_invRootWorld * rUar->world.translate, 7.5f * a_scale,
						"NPC Shoulders");
				}
				if (lUar && lLar) {
					AppendExternalCapsule(a_ioState,
						a_invRootWorld * lUar->world.translate, 5.5f * a_scale,
						a_invRootWorld * lLar->world.translate, 4.5f * a_scale,
						"NPC L Arm");
				}
				if (rUar && rLar) {
					AppendExternalCapsule(a_ioState,
						a_invRootWorld * rUar->world.translate, 5.5f * a_scale,
						a_invRootWorld * rLar->world.translate, 4.5f * a_scale,
						"NPC R Arm");
				}
				if (auto* visWeapon = FindVisibleChild(weaponNode)) {
					const RE::NiPoint3 pGrip = a_invRootWorld * weaponNode->world.translate;
					const RE::NiPoint3 pMid = a_invRootWorld * visWeapon->worldBound.center;
					const RE::NiPoint3 delta = pMid - pGrip;
					const float dist = delta.Length();
					if (dist > 2.5f && dist < 80.0f) {
						RE::NiPoint3 p0 = pGrip + delta * 0.15f;
						RE::NiPoint3 p1 = pGrip + delta * 1.75f;
						const RE::NiPoint3 seg = p1 - p0;
						const float segLen = seg.Length();
						if (segLen > 65.0f)
							p1 = p0 + seg * (65.0f / segLen);
						AppendExternalCapsule(a_ioState, p0, 4.0f * a_scale, p1, 3.0f * a_scale, "NPC Weapon");
					}
				}
			}
		}

		bool IsIgnoredEnvLayer(RE::COL_LAYER a_layer)
		{
			switch (a_layer) {
			case RE::COL_LAYER::kBiped:
			case RE::COL_LAYER::kBipedNoCC:
			case RE::COL_LAYER::kCharController:
			case RE::COL_LAYER::kWeapon:
			case RE::COL_LAYER::kTrigger:
			case RE::COL_LAYER::kWater:
			case RE::COL_LAYER::kNonCollidable:
			case RE::COL_LAYER::kInvisibleWall:
			case RE::COL_LAYER::kDeadBip:
				return true;
			default:
				return false;
			}
		}

		void AddEnvPlaneDedup(
			ColliderRigState& a_ioState,
			const RE::NiPoint3& a_normalLocal,
			const RE::NiPoint3& a_pointLocal,
			const char* a_label)
		{
			if (a_ioState.envPlaneCount >= kMaxEnvPlanes)
				return;

			const float d = DotVec(a_pointLocal, a_normalLocal);
			for (uint32_t i = 0; i < a_ioState.envPlaneCount; ++i) {
				const float4& p = a_ioState.envPlanes[i];
				const float dotN = p.x * a_normalLocal.x + p.y * a_normalLocal.y + p.z * a_normalLocal.z;
				if (dotN > 0.92f && std::abs(p.w - d) < 6.0f)
					return;
			}

			const uint32_t idx = a_ioState.envPlaneCount++;
			a_ioState.envPlanes[idx] = float4(a_normalLocal.x, a_normalLocal.y, a_normalLocal.z, d);
			a_ioState.envPlaneDebug[idx].centerLocal = float3(a_pointLocal.x, a_pointLocal.y, a_pointLocal.z);
			a_ioState.envPlaneDebug[idx].normalLocal = float3(a_normalLocal.x, a_normalLocal.y, a_normalLocal.z);
			a_ioState.envPlaneDebug[idx].label = a_label;
		}

		bool CastAndAddEnvPlane(
			RE::TES* a_tes,
			RE::Actor* a_owner,
			RE::Actor* a_mount,
			const RE::NiTransform& a_invRootWorld,
			const RE::NiPoint3& a_fromWorld,
			const RE::NiPoint3& a_toWorld,
			std::uint32_t a_ownerGroup,
			RE::COL_LAYER a_layer,
			float a_minNormalZ,
			float a_biasAlongNormal,
			const char* a_label,
			ColliderRigState& a_ioState,
			bool a_logOnce = false)
		{
			if (!a_tes || a_ioState.envPlaneCount >= kMaxEnvPlanes)
				return false;

			RE::bhkPickData pick{};
			pick.rayInput.from = RE::hkVector4(a_fromWorld.x * kSkyrimToHavok, a_fromWorld.y * kSkyrimToHavok, a_fromWorld.z * kSkyrimToHavok, 0.0f);
			pick.rayInput.to = RE::hkVector4(a_toWorld.x * kSkyrimToHavok, a_toWorld.y * kSkyrimToHavok, a_toWorld.z * kSkyrimToHavok, 0.0f);
			pick.rayInput.enableShapeCollectionFilter = true;
			pick.rayInput.filterInfo.SetCollisionLayer(a_layer);
			if (a_ownerGroup != 0)
				pick.rayInput.filterInfo.SetSystemGroup(a_ownerGroup);

			a_tes->Pick(pick);
			if (!pick.rayOutput.HasHit() || !pick.rayOutput.rootCollidable) {
				if (a_logOnce)
					logger::info("[ClothSimulation] Env probe '{}' (layer={}) missed (pickFailed={})", a_label, static_cast<int>(a_layer), pick.pickFailed);
				return false;
			}

			const auto layer = pick.rayOutput.rootCollidable->broadPhaseHandle.collisionFilterInfo.GetCollisionLayer();
			auto* hitRef = RE::TESHavokUtilities::FindCollidableRef(*pick.rayOutput.rootCollidable);
			if (a_logOnce) {
				float nDbg[4]{};
				_mm_storeu_ps(nDbg, pick.rayOutput.normal.quad);
				logger::info("[ClothSimulation] Env probe '{}' (qLayer={}) hit layer={} frac={:.3f} n=({:.2f},{:.2f},{:.2f}) ref={} isOwner={}",
					a_label, static_cast<int>(a_layer), static_cast<int>(layer), pick.rayOutput.hitFraction,
					nDbg[0], nDbg[1], nDbg[2],
					hitRef ? hitRef->GetName() : "<null>",
					hitRef == a_owner);
			}
			if (IsIgnoredEnvLayer(layer))
				return false;

			if (hitRef && (hitRef == a_owner || hitRef == a_mount))
				return false;

			float nBuf[4]{};
			_mm_storeu_ps(nBuf, pick.rayOutput.normal.quad);
			RE::NiPoint3 normalWorld{ nBuf[0], nBuf[1], nBuf[2] };
			if (!TryNormalize(normalWorld))
				return false;

			RE::NiPoint3 rayDir = a_toWorld - a_fromWorld;
			if (DotVec(normalWorld, rayDir) > 0.0f)
				normalWorld = normalWorld * -1.0f;

			if (a_minNormalZ > -1.0f && normalWorld.z < a_minNormalZ)
				return false;

			const float frac = std::clamp(pick.rayOutput.hitFraction, 0.0f, 1.0f);
			const RE::NiPoint3 hitWorld = a_fromWorld + rayDir * frac + normalWorld * a_biasAlongNormal;
			RE::NiPoint3 normalLocal = RotateVec(a_invRootWorld.rotate, normalWorld);
			if (!TryNormalize(normalLocal))
				return false;
			const RE::NiPoint3 pointLocal = a_invRootWorld * hitWorld;
			AddEnvPlaneDedup(a_ioState, normalLocal, pointLocal, a_label);
			return true;
		}

		bool ProbeIsSheltered(
			RE::TES* a_tes,
			RE::Actor* a_owner,
			std::uint32_t a_ownerGroup,
			const RE::NiPoint3& a_headPos)
		{
			if (!a_tes)
				return false;
			const RE::NiPoint3 fromWorld{ a_headPos.x, a_headPos.y, a_headPos.z + 6.0f };
			const RE::NiPoint3 toWorld{ a_headPos.x, a_headPos.y, a_headPos.z + 600.0f };
			RE::bhkPickData pick{};
			pick.rayInput.from = RE::hkVector4(fromWorld.x * kSkyrimToHavok, fromWorld.y * kSkyrimToHavok, fromWorld.z * kSkyrimToHavok, 0.0f);
			pick.rayInput.to = RE::hkVector4(toWorld.x * kSkyrimToHavok, toWorld.y * kSkyrimToHavok, toWorld.z * kSkyrimToHavok, 0.0f);
			pick.rayInput.enableShapeCollectionFilter = true;
			pick.rayInput.filterInfo.SetCollisionLayer(RE::COL_LAYER::kDroppingPick);
			if (a_ownerGroup != 0)
				pick.rayInput.filterInfo.SetSystemGroup(a_ownerGroup);

			a_tes->Pick(pick);
			if (!pick.rayOutput.HasHit() || !pick.rayOutput.rootCollidable)
				return false;

			const auto layer = pick.rayOutput.rootCollidable->broadPhaseHandle.collisionFilterInfo.GetCollisionLayer();
			if (IsIgnoredEnvLayer(layer))
				return false;
			if (auto* hitRef = RE::TESHavokUtilities::FindCollidableRef(*pick.rayOutput.rootCollidable); hitRef == a_owner)
				return false;
			return true;
		}

		void GatherProjectileArray(const RE::BSTArray<RE::ProjectileHandle>& a_handles, std::vector<ActiveForceSample>& a_out)
		{
			for (const auto& handle : a_handles) {
				auto projPtr = handle.get();
				RE::Projectile* proj = projPtr.get();
				if (!proj)
					continue;
				auto* base = proj->GetProjectileBase();
				if (!base)
					continue;

				RE::NiPoint3 vel{};
				proj->GetLinearVelocity(vel);
				const bool hasVel = TryNormalize(vel);
				if (!hasVel) {
					const auto& m = proj->data.angle;
					vel = { std::sin(m.z) * std::cos(m.x), std::cos(m.z) * std::cos(m.x), -std::sin(m.x) };
					TryNormalize(vel);
				}

				const auto types = base->data.types;
				if (types.any(RE::BGSProjectileData::Type::kCone)) {
					const float radius = std::clamp(std::max(base->data.collisionRadius * 3.0f, 260.0f), 200.0f, 520.0f);
					const float strength = std::clamp(std::max(base->data.force * 18.0f, 2400.0f), 1200.0f, 3800.0f);
					a_out.push_back({ proj->GetPosition(), vel, radius, strength });
				} else if (types.any(RE::BGSProjectileData::Type::kFlamethrower, RE::BGSProjectileData::Type::kBeam)) {
					a_out.push_back({ proj->GetPosition(), vel, 180.0f, 1150.0f });
				} else if (types.any(RE::BGSProjectileData::Type::kMissile, RE::BGSProjectileData::Type::kGrenade)) {
					a_out.push_back({ proj->GetPosition(), vel, 110.0f, 850.0f });
				}
			}
		}
	}

	void RecordExplosionImpulse(
		const RE::NiPoint3& a_worldPos,
		float a_radius,
		float a_strength,
		const RE::NiPoint3& a_dir,
		float a_duration)
	{
		TimedImpulse imp{};
		imp.worldPos = a_worldPos;
		imp.dir = a_dir;
		TryNormalize(imp.dir);
		imp.radius = std::clamp(a_radius, 60.0f, 950.0f);
		imp.peakStrength = std::clamp(a_strength, 200.0f, 4500.0f);
		imp.age = 0.0f;
		imp.duration = std::clamp(a_duration, 0.1f, 1.5f);

		std::lock_guard<std::mutex> lock(g_impulseMutex);
		if (g_timedImpulses.size() >= kMaxTimedImpulses) {
			g_timedImpulses.erase(g_timedImpulses.begin());
		}
		g_timedImpulses.push_back(imp);
	}

	void UpdateWorldForcesAndWeather(float a_dt)
	{
		g_worldClock += a_dt;
		g_frameForces.clear();

		// 1. Advance timed explosion/shout impulses and copy active ones
		{
			std::lock_guard<std::mutex> lock(g_impulseMutex);
			for (auto it = g_timedImpulses.begin(); it != g_timedImpulses.end();) {
				it->age += a_dt;
				if (it->age >= it->duration) {
					it = g_timedImpulses.erase(it);
					continue;
				}
				const float t = std::clamp(it->age / std::max(it->duration, 0.01f), 0.0f, 1.0f);
				const float decay = (1.0f - t) * (1.0f - t);
				g_frameForces.push_back({ it->worldPos, it->dir, it->radius, it->peakStrength * decay });
				++it;
			}
		}

		// 2. Snapshot live directional shout / flamethrower / missile wakes from Projectile::Manager
		if (auto* projMgr = RE::Projectile::Manager::GetSingleton()) {
			RE::BSSpinLockGuard lock(projMgr->projectileLock);
			GatherProjectileArray(projMgr->unlimited, g_frameForces);
			GatherProjectileArray(projMgr->limited, g_frameForces);
		}

		// 3. Query global weather rain & wetness once per frame (reusing CS WetnessEffects when active)
		g_frameInterior = Util::IsInterior();
		g_frameRain = 0.0f;
		g_frameWeatherWetness = 0.0f;
		if (!g_frameInterior) {
			if (globals::features::wetnessEffects.loaded && globals::features::wetnessEffects.settings.EnableWetnessEffects) {
				const auto wd = globals::features::wetnessEffects.GetCommonBufferData();
				g_frameRain = std::clamp(wd.Raining, 0.0f, 1.0f);
				g_frameWeatherWetness = std::clamp(wd.Wetness, 0.0f, 1.0f);
			} else if (auto* sky = RE::Sky::GetSingleton()) {  // engine-read: game thread ShadingFieldCapture
				if (sky->currentWeather && sky->currentWeather->data.flags.any(RE::TESWeather::WeatherDataFlag::kRainy)) {
					g_frameRain = 0.65f;
					g_frameWeatherWetness = 0.65f;
				}
			}
		}

		// Bound cache growth during long play sessions
		if (g_envCache.size() > kMaxEnvCacheEntries)
			g_envCache.clear();
		if (g_wetnessCache.size() > kMaxWetnessEntries)
			g_wetnessCache.clear();
	}

	void ResetWorldInteractionState()
	{
		{
			std::lock_guard<std::mutex> lock(g_impulseMutex);
			g_timedImpulses.clear();
		}
		g_frameForces.clear();
		g_envCache.clear();
		g_wetnessCache.clear();
		g_frameRain = 0.0f;
		g_frameWeatherWetness = 0.0f;
		g_worldClock = 0.0f;
	}

	void EvaluateWorldInteraction(
		RE::Actor* a_ownerActor,
		const RE::NiTransform& a_rootWorld,
		const RE::NiTransform& a_invRootWorld,
		float a_radiusScale,
		float a_cameraDist,
		float a_frameDt,
		bool a_collideActors,
		bool a_collideEnv,
		bool a_enableWater,
		bool a_enableForces,
		bool a_enableWetness,
		ColliderRigState& a_ioState)
	{
		// Lock self-capsule boundary before appending external actor/mount capsules
		a_ioState.selfCapsuleCount = a_ioState.capsuleCount;
		a_ioState.envPlaneCount = 0;
		a_ioState.waterParams = float4(-1e5f, 0.0f, 0.0f, 0.0f);
		a_ioState.forceFieldCount = 0;
		a_ioState.wetness = 0.0f;
		a_ioState.wetnessSource = 0;
		a_ioState.isSheltered = false;

		if (!a_ownerActor)
			return;

		const bool isDistantLod = (a_cameraDist > kWorldLodFullDist);
		RE::NiPointer<RE::Actor> mountPtr;
		RE::Actor* mount = a_ownerActor->GetMount(mountPtr) ? mountPtr.get() : nullptr;

		// =========================================================================
		// Tier 1: Mount & Nearby Actor Colliders (skip nearby NPCs beyond 600u LOD)
		// =========================================================================
		if (a_collideActors) {
			const float scale = std::clamp(a_radiusScale, 0.6f, 1.5f);
			if (mount) {
				AppendMountCapsules(mount, a_invRootWorld, scale, a_ioState);
			}
			if (!isDistantLod) {
				AppendNearbyActorCapsules(a_ownerActor, mount, a_invRootWorld, scale, a_ioState);
			}
		}

		// Resolve pelvis/spine/head/foot world heights once for Tier 2, Tier 3, Wetness & Forces
		const RE::NiPoint3 rootPos = a_rootWorld.translate;
		RE::NiPoint3 pelvisWorld = rootPos + RE::NiPoint3(0.0f, 0.0f, 68.0f);
		RE::NiPoint3 spineWorld = rootPos + RE::NiPoint3(0.0f, 0.0f, 88.0f);
		RE::NiPoint3 headWorld = rootPos + RE::NiPoint3(0.0f, 0.0f, 128.0f);
		float footWorldZ = rootPos.z;
		float headWorldZ = rootPos.z + 128.0f;

		if (auto* actor3D = a_ownerActor->Get3D(false); actor3D && actor3D->AsNode()) {
			auto* skel = actor3D->AsNode();
			if (auto* b = skel->GetObjectByName(RE::BSFixedString("NPC Pelvis [Pelv]")))
				pelvisWorld = b->world.translate;
			if (auto* b = skel->GetObjectByName(RE::BSFixedString("NPC Spine2 [Spn2]")))
				spineWorld = b->world.translate;
			if (auto* b = skel->GetObjectByName(RE::BSFixedString("NPC Head [Head]"))) {
				headWorld = b->world.translate;
				headWorldZ = headWorld.z + 8.0f;
			}
			if (auto* lf = skel->GetObjectByName(RE::BSFixedString("NPC L Foot [Lft ]")))
				footWorldZ = std::min(footWorldZ, lf->world.translate.z);
			if (auto* rf = skel->GetObjectByName(RE::BSFixedString("NPC R Foot [Rft ]")))
				footWorldZ = std::min(footWorldZ, rf->world.translate.z);
		}

		// =========================================================================
		// Tier 2: Havok Environment Contact Planes (stationary-cached + distance LOD)
		// =========================================================================
		const auto formID = a_ownerActor->GetFormID();
		const auto sitState = a_ownerActor->AsActorState() ? a_ownerActor->AsActorState()->GetSitSleepState() : RE::SIT_SLEEP_STATE::kNormal;
		RE::NiPoint3 rootFwd = RotateVec(a_rootWorld.rotate, { 0.0f, 1.0f, 0.0f });
		TryNormalize(rootFwd);

		auto& envCache = g_envCache[formID];
		envCache.cacheAge += a_frameDt;
		const bool movedFar = pelvisWorld.GetSquaredDistance(envCache.lastPelvisPos) > kEnvCacheMaxMoveSq;
		const bool turned = DotVec(rootFwd, envCache.lastRootFwd) < kEnvCacheMinFwdDot;
		const bool sitChanged = (sitState != envCache.lastSitState);
		const bool cacheValid = (!movedFar && !turned && !sitChanged && envCache.cacheAge < kEnvCacheMaxAge);

		bool isSheltered = envCache.sheltered;
		if (a_collideEnv || (a_enableWetness && !g_frameInterior && g_frameRain > 0.02f)) {
			if (cacheValid && a_frameDt > 0.0f) {
				if (a_collideEnv) {
					a_ioState.envPlaneCount = envCache.envCount;
					for (uint32_t i = 0; i < envCache.envCount; ++i) {
						a_ioState.envPlanes[i] = envCache.envPlanes[i];
						a_ioState.envPlaneDebug[i] = envCache.envDebug[i];
					}
				}
			} else if (auto* tes = RE::TES::GetSingleton()) {  // engine-read: game thread ShadingFieldCapture
				RE::CFilter ownerFilter{};
				a_ownerActor->GetCollisionFilterInfo(ownerFilter);
				const std::uint32_t ownerGroup = ownerFilter.GetSystemGroup();

				if (a_collideEnv) {
					static bool s_loggedProbe = false;
					const bool logNow = !s_loggedProbe && a_ownerActor->IsPlayerRef();
					if (logNow) {
						s_loggedProbe = true;
						logger::info("[ClothSimulation] Owner collision filter: layer={} group={} raw=0x{:08X}",
							static_cast<int>(ownerFilter.GetCollisionLayer()), ownerGroup, ownerFilter.filter);
					}

					// Probe 1: Sloped Ground Plane
					bool gotGround = CastAndAddEnvPlane(
						tes, a_ownerActor, mount, a_invRootWorld,
						pelvisWorld + RE::NiPoint3(0.0f, 0.0f, 15.0f),
						pelvisWorld - RE::NiPoint3(0.0f, 0.0f, 130.0f),
						ownerGroup, RE::COL_LAYER::kDroppingPick,
						0.35f, 1.5f, "Ground", a_ioState, logNow);
					if (!gotGround) {
						gotGround = CastAndAddEnvPlane(
							tes, a_ownerActor, mount, a_invRootWorld,
							RE::NiPoint3(pelvisWorld.x, pelvisWorld.y, footWorldZ + 20.0f),
							RE::NiPoint3(pelvisWorld.x, pelvisWorld.y, footWorldZ - 48.0f),
							ownerGroup, RE::COL_LAYER::kUnidentified,
							0.35f, 1.5f, "Ground", a_ioState, logNow);
					}
					if (!gotGround) {
						float landZ = 0.0f;
						if (tes->GetLandHeight(pelvisWorld, landZ) && std::isfinite(landZ) &&
							landZ <= pelvisWorld.z && landZ >= footWorldZ - 64.0f) {
							const RE::NiPoint3 hitWorld{ pelvisWorld.x, pelvisWorld.y, landZ + 1.5f };
							RE::NiPoint3 normalLocal = RotateVec(a_invRootWorld.rotate, RE::NiPoint3(0.0f, 0.0f, 1.0f));
							if (TryNormalize(normalLocal)) {
								AddEnvPlaneDedup(a_ioState, normalLocal, a_invRootWorld * hitWorld, "Ground");
								if (logNow)
									logger::info("[ClothSimulation] Env probe 'Ground' used GetLandHeight z={:.2f} (footZ={:.2f})", landZ, footWorldZ);
							}
						}
					}

					// Probes 2-3: Sitting / Furniture seat & backrest planes
					if (sitState == RE::SIT_SLEEP_STATE::kIsSitting || sitState == RE::SIT_SLEEP_STATE::kWantToSit) {
						CastAndAddEnvPlane(
							tes, a_ownerActor, mount, a_invRootWorld,
							pelvisWorld + RE::NiPoint3(0.0f, 0.0f, 8.0f),
							pelvisWorld - RE::NiPoint3(0.0f, 0.0f, 32.0f),
							ownerGroup, RE::COL_LAYER::kDroppingPick,
							0.55f, 1.0f, "Seat", a_ioState);

						RE::NiPoint3 actorBack = rootFwd * -1.0f;
						if (TryNormalize(actorBack)) {
							CastAndAddEnvPlane(
								tes, a_ownerActor, mount, a_invRootWorld,
								spineWorld,
								spineWorld + actorBack * 38.0f,
								ownerGroup, RE::COL_LAYER::kDroppingPick,
								-2.0f, 1.0f, "Backrest", a_ioState);
						}
					}

					// Probes 4-7: Nearby walls / pillars (skipped for distant NPCs beyond 600u LOD)
					if (!isDistantLod) {
						const RE::NiPoint3 wallOrigin = pelvisWorld + RE::NiPoint3(0.0f, 0.0f, 12.0f);
						const RE::NiPoint3 localDirs[4] = {
							{ 0.0f, -1.0f, 0.0f },  // Back
							{ 0.0f, 1.0f, 0.0f },   // Front
							{ -1.0f, 0.0f, 0.0f },  // Left
							{ 1.0f, 0.0f, 0.0f },   // Right
						};
						for (const auto& ld : localDirs) {
							RE::NiPoint3 wd = RotateVec(a_rootWorld.rotate, ld);
							if (!TryNormalize(wd))
								continue;
							CastAndAddEnvPlane(
								tes, a_ownerActor, mount, a_invRootWorld,
								wallOrigin + wd * 10.0f,
								wallOrigin + wd * 44.0f,
								ownerGroup, RE::COL_LAYER::kDroppingPick,
								-2.0f, 0.5f, "Wall", a_ioState);
						}
					}
				}

				if (a_enableWetness && !g_frameInterior && g_frameRain > 0.02f) {
					isSheltered = ProbeIsSheltered(tes, a_ownerActor, ownerGroup, headWorld);
				} else {
					isSheltered = g_frameInterior;
				}

				// Store updated cache snapshot
				envCache.lastPelvisPos = pelvisWorld;
				envCache.lastRootFwd = rootFwd;
				envCache.lastSitState = sitState;
				envCache.envCount = a_ioState.envPlaneCount;
				for (uint32_t i = 0; i < a_ioState.envPlaneCount; ++i) {
					envCache.envPlanes[i] = a_ioState.envPlanes[i];
					envCache.envDebug[i] = a_ioState.envPlaneDebug[i];
				}
				envCache.sheltered = isSheltered;
				envCache.cacheAge = 0.0f;
			}
		}

		// =========================================================================
		// Tier 3: Water Surface Detection (buoyancy, hydrodynamic drag, slow current)
		// =========================================================================
		float waterWorldZ = -1e9f;
		bool hasWater = false;
		if (a_enableWater || a_enableWetness) {
			if (auto* cell = a_ownerActor->GetParentCell()) {
				float wh = 0.0f;
				if (cell->GetWaterHeight(pelvisWorld, wh) && std::isfinite(wh) && wh > -1e5f && wh < 1e5f) {
					waterWorldZ = wh;
					hasWater = true;
				} else if (!cell->IsInteriorCell()) {
					const float extWh = cell->GetExteriorWaterHeight();
					if (std::isfinite(extWh) && extWh > -1e5f && extWh < 1e5f) {
						waterWorldZ = extWh;
						hasWater = true;
					}
				}
			}
			if (!hasWater) {
				const float actorWh = a_ownerActor->GetWaterHeight();
				if (std::isfinite(actorWh) && actorWh > -1e5f && actorWh < 1e5f) {
					waterWorldZ = actorWh;
					hasWater = true;
				}
			}

			if (a_enableWater && hasWater && waterWorldZ > footWorldZ - 18.0f && waterWorldZ < headWorldZ + 2000.0f) {
				const float waterLocalZ = (a_invRootWorld * RE::NiPoint3(rootPos.x, rootPos.y, waterWorldZ)).z;
				a_ioState.waterParams = float4(waterLocalZ, 65.0f, 6.5f, 1.0f);
			}
		}

		// =========================================================================
		// Tier 4: Wetness System Integration (rain exposure, water soaking, drying)
		// =========================================================================
		if (a_enableWetness) {
			auto& wState = g_wetnessCache[formID];
			const float bodyHeight = std::max(headWorldZ - footWorldZ, 40.0f);
			float submergeFrac = hasWater ? std::clamp((waterWorldZ - footWorldZ) / bodyHeight, 0.0f, 1.0f) : 0.0f;
			if (a_ownerActor->IsInWater())
				submergeFrac = std::max(submergeFrac, 0.6f);

			if (submergeFrac > 0.05f) {
				const float target = std::min(1.0f, 0.55f + submergeFrac * 0.65f);
				if (wState.wetness < target)
					wState.wetness = std::min(target, wState.wetness + 1.6f * a_frameDt);
				wState.source = 2;  // Soaked
			} else if (!g_frameInterior && !isSheltered && g_frameRain > 0.02f) {
				const float target = std::max(g_frameRain, g_frameWeatherWetness * 0.85f);
				const float rate = 0.08f + 0.16f * g_frameRain;
				if (wState.wetness < target)
					wState.wetness = std::min(target, wState.wetness + rate * a_frameDt);
				else
					wState.wetness = std::max(target, wState.wetness - (1.0f / 45.0f) * a_frameDt);
				wState.source = 1;  // Rain
			} else {
				const float dryRate = g_frameInterior ? (1.0f / 25.0f) : (1.0f / 45.0f);
				wState.wetness = std::max(0.0f, wState.wetness - dryRate * a_frameDt);
				wState.source = (wState.wetness > 0.01f) ? 3 : 0;  // Drying / Dry
			}

			a_ioState.wetness = std::clamp(wState.wetness, 0.0f, 1.0f);
			a_ioState.wetnessSource = wState.source;
			a_ioState.isSheltered = isSheltered;
		}

		// =========================================================================
		// Tier 5: Gameplay Forces & Explosions (radial blasts + shout/spell jets)
		// =========================================================================
		if (a_enableForces && !g_frameForces.empty()) {
			struct CandidateForce
			{
				ActiveForceSample sample;
				float score = 0.0f;
			};
			std::vector<CandidateForce> matches;
			for (const auto& f : g_frameForces) {
				const float maxRange = f.radius + 120.0f;
				const float distSq = pelvisWorld.GetSquaredDistance(f.worldPos);
				if (distSq <= maxRange * maxRange && f.strength > 1.0f) {
					const float dist = std::sqrt(distSq);
					const float approxFalloff = std::max(0.05f, 1.0f - dist / maxRange);
					matches.push_back({ f, f.strength * approxFalloff });
				}
			}

			if (!matches.empty()) {
				std::sort(matches.begin(), matches.end(), [](const CandidateForce& a, const CandidateForce& b) {
					return a.score > b.score;
				});
				const size_t n = std::min(matches.size(), static_cast<size_t>(kMaxForceFields));
				a_ioState.forceFieldCount = static_cast<uint32_t>(n);
				for (size_t i = 0; i < n; ++i) {
					const auto& f = matches[i].sample;
					const RE::NiPoint3 originLocal = a_invRootWorld * f.worldPos;
					RE::NiPoint3 dirLocal = RotateVec(a_invRootWorld.rotate, f.dir);
					const bool isDir = TryNormalize(dirLocal);
					if (!isDir)
						dirLocal = { 0.0f, 0.0f, 0.0f };

					a_ioState.forcePosRadius[i] = float4(originLocal.x, originLocal.y, originLocal.z, f.radius);
					a_ioState.forceDirStrength[i] = float4(dirLocal.x, dirLocal.y, dirLocal.z, f.strength);
					a_ioState.forceDebug[i] = {
						{ originLocal.x, originLocal.y, originLocal.z },
						{ dirLocal.x, dirLocal.y, dirLocal.z },
						f.radius,
						f.strength,
						isDir
					};
				}
			}
		}
	}
}
