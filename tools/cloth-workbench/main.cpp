#define NOMINMAX
#define WIN32_LEAN_AND_MEAN

#include "NifReader.h"
#include "ClothCookerOffline.h"
#include "ClothDiagnostics.h"
#include "InteractiveViewport.h"

#include <Windows.h>
#include <d3d11.h>
#include <d3dcompiler.h>
#include <wincodec.h>
#include <wrl/client.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace
{
	// =========================================================================
	// WIC Image Load / Save (RGBA8 PNG)
	// =========================================================================
	struct ComInitGuard
	{
		HRESULT hr = E_FAIL;
		ComInitGuard() { hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED); }
		~ComInitGuard() { if (SUCCEEDED(hr)) CoUninitialize(); }
	};

	bool LoadPngRgbaWic(const std::filesystem::path& path, ClothOffline::UvMaskTexture& outMask, std::string& outErr)
	{
		ComPtr<IWICImagingFactory> factory;
		HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory));
		if (FAILED(hr)) { outErr = "WIC factory creation failed"; return false; }

		ComPtr<IWICBitmapDecoder> decoder;
		hr = factory->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ, WICDecodeMetadataCacheOnLoad, &decoder);
		if (FAILED(hr)) { outErr = "Failed to open PNG mask: " + path.string(); return false; }

		ComPtr<IWICBitmapFrameDecode> frame;
		hr = decoder->GetFrame(0, &frame);
		if (FAILED(hr)) { outErr = "Failed to decode PNG frame"; return false; }

		UINT w = 0, h = 0;
		frame->GetSize(&w, &h);
		if (w == 0 || h == 0) { outErr = "Empty PNG mask"; return false; }

		ComPtr<IWICFormatConverter> conv;
		hr = factory->CreateFormatConverter(&conv);
		if (FAILED(hr)) return false;
		hr = conv->Initialize(frame.Get(), GUID_WICPixelFormat32bppRGBA, WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom);
		if (FAILED(hr)) { outErr = "Failed to convert PNG mask to RGBA"; return false; }

		outMask.width = w;
		outMask.height = h;
		outMask.rgba.resize(static_cast<size_t>(w) * h * 4);
		hr = conv->CopyPixels(nullptr, w * 4, static_cast<UINT>(outMask.rgba.size()), outMask.rgba.data());
		if (FAILED(hr)) { outErr = "Failed to copy PNG mask pixels"; return false; }
		return true;
	}

	bool SavePngRgbaWic(const std::filesystem::path& path, uint32_t width, uint32_t height, const std::vector<uint8_t>& rgba, std::string& outErr)
	{
		if (width == 0 || height == 0 || rgba.size() < static_cast<size_t>(width) * height * 4) {
			outErr = "Invalid image buffer";
			return false;
		}
		std::error_code ec;
		if (path.has_parent_path())
			std::filesystem::create_directories(path.parent_path(), ec);

		ComPtr<IWICImagingFactory> factory;
		HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory));
		if (FAILED(hr)) { outErr = "WIC factory creation failed"; return false; }

		ComPtr<IWICStream> stream;
		hr = factory->CreateStream(&stream);
		if (FAILED(hr)) return false;
		hr = stream->InitializeFromFilename(path.c_str(), GENERIC_WRITE);
		if (FAILED(hr)) { outErr = "Failed to create output PNG: " + path.string(); return false; }

		ComPtr<IWICBitmapEncoder> encoder;
		hr = factory->CreateEncoder(GUID_ContainerFormatPng, nullptr, &encoder);
		if (FAILED(hr)) return false;
		hr = encoder->Initialize(stream.Get(), WICBitmapEncoderNoCache);
		if (FAILED(hr)) return false;

		ComPtr<IWICBitmapFrameEncode> frame;
		hr = encoder->CreateNewFrame(&frame, nullptr);
		if (FAILED(hr)) return false;
		hr = frame->Initialize(nullptr);
		if (FAILED(hr)) return false;
		hr = frame->SetSize(width, height);
		if (FAILED(hr)) return false;

		WICPixelFormatGUID fmt = GUID_WICPixelFormat32bppBGRA;
		hr = frame->SetPixelFormat(&fmt);
		if (FAILED(hr)) return false;

		std::vector<uint8_t> bgra(static_cast<size_t>(width) * height * 4);
		for (size_t i = 0; i < static_cast<size_t>(width) * height; ++i) {
			bgra[i * 4 + 0] = rgba[i * 4 + 2];
			bgra[i * 4 + 1] = rgba[i * 4 + 1];
			bgra[i * 4 + 2] = rgba[i * 4 + 0];
			bgra[i * 4 + 3] = rgba[i * 4 + 3];
		}

		hr = frame->WritePixels(height, width * 4, static_cast<UINT>(bgra.size()), bgra.data());
		if (FAILED(hr)) { outErr = "WritePixels failed"; return false; }
		hr = frame->Commit();
		if (FAILED(hr)) return false;
		hr = encoder->Commit();
		return SUCCEEDED(hr);
	}

	// =========================================================================
	// Software Rasterizer & Drawing Helpers
	// =========================================================================
	struct Canvas
	{
		uint32_t width = 0;
		uint32_t height = 0;
		std::vector<uint8_t> rgba;
		std::vector<float> zbuf;

		Canvas(uint32_t w, uint32_t h, uint8_t bgR = 18, uint8_t bgG = 20, uint8_t bgB = 26)
			: width(w), height(h), rgba(static_cast<size_t>(w) * h * 4, 255), zbuf(static_cast<size_t>(w) * h, 1e30f)
		{
			for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
				rgba[i * 4 + 0] = bgR;
				rgba[i * 4 + 1] = bgG;
				rgba[i * 4 + 2] = bgB;
				rgba[i * 4 + 3] = 255;
			}
		}

		void SetPixel(int x, int y, uint8_t r, uint8_t g, uint8_t b, float z = -1e29f)
		{
			if (x < 0 || y < 0 || x >= static_cast<int>(width) || y >= static_cast<int>(height))
				return;
			const size_t idx = static_cast<size_t>(y) * width + static_cast<size_t>(x);
			if (z > zbuf[idx])
				return;
			zbuf[idx] = z;
			rgba[idx * 4 + 0] = r;
			rgba[idx * 4 + 1] = g;
			rgba[idx * 4 + 2] = b;
			rgba[idx * 4 + 3] = 255;
		}

		void BlendPixel(int x, int y, uint8_t r, uint8_t g, uint8_t b, float alpha)
		{
			if (x < 0 || y < 0 || x >= static_cast<int>(width) || y >= static_cast<int>(height))
				return;
			const size_t idx = static_cast<size_t>(y) * width + static_cast<size_t>(x);
			rgba[idx * 4 + 0] = static_cast<uint8_t>(std::clamp(rgba[idx * 4 + 0] * (1.0f - alpha) + r * alpha, 0.0f, 255.0f));
			rgba[idx * 4 + 1] = static_cast<uint8_t>(std::clamp(rgba[idx * 4 + 1] * (1.0f - alpha) + g * alpha, 0.0f, 255.0f));
			rgba[idx * 4 + 2] = static_cast<uint8_t>(std::clamp(rgba[idx * 4 + 2] * (1.0f - alpha) + b * alpha, 0.0f, 255.0f));
		}

		void FillRect(int x0, int y0, int x1, int y1, uint8_t r, uint8_t g, uint8_t b)
		{
			const int cx0 = std::max(0, x0);
			const int cy0 = std::max(0, y0);
			const int cx1 = std::min(static_cast<int>(width), x1);
			const int cy1 = std::min(static_cast<int>(height), y1);
			for (int y = cy0; y < cy1; ++y) {
				for (int x = cx0; x < cx1; ++x) {
					const size_t idx = static_cast<size_t>(y) * width + static_cast<size_t>(x);
					rgba[idx * 4 + 0] = r;
					rgba[idx * 4 + 1] = g;
					rgba[idx * 4 + 2] = b;
					rgba[idx * 4 + 3] = 255;
				}
			}
		}

		void BlendRect(int x0, int y0, int x1, int y1, uint8_t r, uint8_t g, uint8_t b, float alpha)
		{
			const int cx0 = std::max(0, x0);
			const int cy0 = std::max(0, y0);
			const int cx1 = std::min(static_cast<int>(width), x1);
			const int cy1 = std::min(static_cast<int>(height), y1);
			const float invA = 1.0f - alpha;
			for (int y = cy0; y < cy1; ++y) {
				for (int x = cx0; x < cx1; ++x) {
					const size_t idx = static_cast<size_t>(y) * width + static_cast<size_t>(x);
					rgba[idx * 4 + 0] = static_cast<uint8_t>(std::clamp(rgba[idx * 4 + 0] * invA + r * alpha, 0.0f, 255.0f));
					rgba[idx * 4 + 1] = static_cast<uint8_t>(std::clamp(rgba[idx * 4 + 1] * invA + g * alpha, 0.0f, 255.0f));
					rgba[idx * 4 + 2] = static_cast<uint8_t>(std::clamp(rgba[idx * 4 + 2] * invA + b * alpha, 0.0f, 255.0f));
					rgba[idx * 4 + 3] = 255;
				}
			}
		}

		void StrokeRect(int x0, int y0, int x1, int y1, uint8_t r, uint8_t g, uint8_t b)
		{
			if (x1 <= x0 || y1 <= y0) return;
			for (int x = x0; x < x1; ++x) {
				BlendPixel(x, y0, r, g, b, 1.0f);
				BlendPixel(x, y1 - 1, r, g, b, 1.0f);
			}
			for (int y = y0; y < y1; ++y) {
				BlendPixel(x0, y, r, g, b, 1.0f);
				BlendPixel(x1 - 1, y, r, g, b, 1.0f);
			}
		}

		void DrawLine(int x0, int y0, int x1, int y1, uint8_t r, uint8_t g, uint8_t b,
			float z0 = -1e28f, float z1 = -1e28f, bool depthTest = false,
			int clipX0 = 0, int clipY0 = 0, int clipX1 = -1, int clipY1 = -1, float alpha = 0.75f)
		{
			if (clipX1 < 0) clipX1 = static_cast<int>(width);
			if (clipY1 < 0) clipY1 = static_cast<int>(height);
			const int dx = std::abs(x1 - x0), dy = std::abs(y1 - y0);
			const int steps = std::max(dx, dy);
			auto inClip = [&](int px, int py) {
				return px >= clipX0 && py >= clipY0 && px < clipX1 && py < clipY1 &&
				       px >= 0 && py >= 0 && px < static_cast<int>(width) && py < static_cast<int>(height);
			};
			if (steps == 0) {
				if (!inClip(x0, y0)) return;
				if (depthTest) SetPixel(x0, y0, r, g, b, z0);
				else BlendPixel(x0, y0, r, g, b, alpha);
				return;
			}
			for (int i = 0; i <= steps; ++i) {
				const float t = static_cast<float>(i) / static_cast<float>(steps);
				const int px = static_cast<int>(std::lround(x0 + (x1 - x0) * t));
				const int py = static_cast<int>(std::lround(y0 + (y1 - y0) * t));
				if (!inClip(px, py)) continue;
				if (depthTest) {
					const float pz = z0 + (z1 - z0) * t;
					const size_t idx = static_cast<size_t>(py) * width + static_cast<size_t>(px);
					if (pz <= zbuf[idx] + 0.01f) {
						rgba[idx * 4 + 0] = r; rgba[idx * 4 + 1] = g; rgba[idx * 4 + 2] = b;
					}
				} else {
					BlendPixel(px, py, r, g, b, alpha);
				}
			}
		}

		void DrawTri2D(int x0, int y0, float z0, int x1, int y1, float z1, int x2, int y2, float z2,
			Nif::float3 c0, Nif::float3 c1, Nif::float3 c2,
			int clipX0, int clipY0, int clipX1, int clipY1)
		{
			const int minX = std::max(clipX0, std::min({ x0, x1, x2 }));
			const int maxX = std::min(clipX1 - 1, std::max({ x0, x1, x2 }));
			const int minY = std::max(clipY0, std::min({ y0, y1, y2 }));
			const int maxY = std::min(clipY1 - 1, std::max({ y0, y1, y2 }));
			const float area = static_cast<float>((x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0));
			if (std::abs(area) < 0.5f) return;
			const float invA = 1.0f / area;
			for (int py = minY; py <= maxY; ++py) {
				for (int px = minX; px <= maxX; ++px) {
					const float w0 = static_cast<float>((x1 - px) * (y2 - py) - (y1 - py) * (x2 - px)) * invA;
					const float w1 = static_cast<float>((x2 - px) * (y0 - py) - (y2 - py) * (x0 - px)) * invA;
					const float w2 = 1.0f - w0 - w1;
					if (w0 < -1e-4f || w1 < -1e-4f || w2 < -1e-4f) continue;
					const float pz = w0 * z0 + w1 * z1 + w2 * z2;
					const size_t idx = static_cast<size_t>(py) * width + static_cast<size_t>(px);
					if (pz < zbuf[idx]) {
						zbuf[idx] = pz;
						rgba[idx * 4 + 0] = static_cast<uint8_t>(std::clamp((w0 * c0.x + w1 * c1.x + w2 * c2.x) * 255.0f, 0.0f, 255.0f));
						rgba[idx * 4 + 1] = static_cast<uint8_t>(std::clamp((w0 * c0.y + w1 * c1.y + w2 * c2.y) * 255.0f, 0.0f, 255.0f));
						rgba[idx * 4 + 2] = static_cast<uint8_t>(std::clamp((w0 * c0.z + w1 * c1.z + w2 * c2.z) * 255.0f, 0.0f, 255.0f));
						rgba[idx * 4 + 3] = 255;
					}
				}
			}
		}
	};

	// Compact 5x7 ASCII Bitmap Font (MSB = left pixel of 5-pixel row)
	std::array<uint8_t, 7> GetGlyph5x7(char rawCh)
	{
		const char ch = static_cast<char>(std::toupper(static_cast<unsigned char>(rawCh)));
		switch (ch) {
		case 'A': return { 0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11 };
		case 'B': return { 0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E };
		case 'C': return { 0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E };
		case 'D': return { 0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C };
		case 'E': return { 0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F };
		case 'F': return { 0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10 };
		case 'G': return { 0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0E };
		case 'H': return { 0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11 };
		case 'I': return { 0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E };
		case 'J': return { 0x07, 0x02, 0x02, 0x02, 0x02, 0x12, 0x0C };
		case 'K': return { 0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11 };
		case 'L': return { 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F };
		case 'M': return { 0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11 };
		case 'N': return { 0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11 };
		case 'O': return { 0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E };
		case 'P': return { 0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10 };
		case 'Q': return { 0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D };
		case 'R': return { 0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11 };
		case 'S': return { 0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E };
		case 'T': return { 0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04 };
		case 'U': return { 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E };
		case 'V': return { 0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04 };
		case 'W': return { 0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11 };
		case 'X': return { 0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11 };
		case 'Y': return { 0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04 };
		case 'Z': return { 0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F };
		case '0': return { 0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E };
		case '1': return { 0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E };
		case '2': return { 0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F };
		case '3': return { 0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E };
		case '4': return { 0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02 };
		case '5': return { 0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E };
		case '6': return { 0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E };
		case '7': return { 0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08 };
		case '8': return { 0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E };
		case '9': return { 0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C };
		case '-': return { 0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00 };
		case '.': return { 0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x06 };
		case ':': return { 0x00, 0x06, 0x06, 0x00, 0x06, 0x06, 0x00 };
		case '/': return { 0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10 };
		case '!': return { 0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04 };
		case '+': return { 0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00 };
		case '>': return { 0x10, 0x08, 0x04, 0x02, 0x04, 0x08, 0x10 };
		case '%': return { 0x19, 0x1A, 0x02, 0x04, 0x08, 0x0B, 0x13 };
		case '(': return { 0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02 };
		case ')': return { 0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08 };
		case ',': return { 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x08 };
		case '_': return { 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1F };
		case '[': return { 0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E };
		case ']': return { 0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E };
		case '|': return { 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04 };
		case '=': return { 0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00 };
		case '<': return { 0x02, 0x04, 0x08, 0x10, 0x08, 0x04, 0x02 };
		case '@': return { 0x0E, 0x11, 0x17, 0x15, 0x17, 0x10, 0x0E };
		case '*': return { 0x04, 0x15, 0x0E, 0x1F, 0x0E, 0x15, 0x04 };
		default:  return { 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 };
		}
	}

	int DrawText5x7(Canvas& canvas, int x, int y, std::string_view text, int scale, uint8_t r, uint8_t g, uint8_t b)
	{
		const int adv = 6 * scale;
		int curX = x;
		for (char ch : text) {
			if (ch != ' ') {
				const auto gbits = GetGlyph5x7(ch);
				for (int row = 0; row < 7; ++row) {
					for (int col = 0; col < 5; ++col) {
						if (gbits[row] & (1u << (4 - col))) {
							for (int sy = 0; sy < scale; ++sy)
								for (int sx = 0; sx < scale; ++sx)
									canvas.BlendPixel(curX + col * scale + sx, y + row * scale + sy, r, g, b, 1.0f);
						}
					}
				}
			}
			curX += adv;
		}
		return curX - x;
	}

	struct HudTag
	{
		std::string text;
		uint8_t r, g, b;
	};

	constexpr int kHudBarHeight = 22;

	void DrawHudBar(
		Canvas& canvas,
		std::string_view phaseLabel,
		uint32_t frame,
		uint32_t totalFrames,
		const Nif::float3& windWorld,
		bool waterActive,
		float wetness,
		bool blastActive,
		bool benchActive,
		bool wallActive)
	{
		canvas.FillRect(0, 0, static_cast<int>(canvas.width), kHudBarHeight - 1, 13, 15, 21);
		canvas.FillRect(0, kHudBarHeight - 1, static_cast<int>(canvas.width), kHudBarHeight, 55, 62, 76);

		const int scale = (canvas.width >= 600u) ? 2 : 1;
		const int textY = (kHudBarHeight - 7 * scale) / 2;

		int cursorX = 8;
		cursorX += DrawText5x7(canvas, cursorX, textY, phaseLabel, scale, 130, 215, 255);
		cursorX += 8 * scale;

		char fbuf[48]{};
		std::snprintf(fbuf, sizeof(fbuf), "F %04u/%04u", frame, totalFrames);
		DrawText5x7(canvas, cursorX, textY, fbuf, scale, 215, 222, 234);

		const float windMag = std::hypot(windWorld.x, windWorld.y);
		std::vector<HudTag> tags;
		if (windMag > 1.0f) {
			char wbuf[32]{};
			std::snprintf(wbuf, sizeof(wbuf), "WIND %d", static_cast<int>(std::lround(windMag)));
			tags.push_back({ wbuf, 110, 205, 255 });
		}
		if (waterActive) tags.push_back({ "WATER", 70, 205, 245 });
		if (wetness > 0.01f) {
			char wetbuf[32]{};
			std::snprintf(wetbuf, sizeof(wetbuf), "WET %.2f", wetness);
			tags.push_back({ wetbuf, 95, 180, 240 });
		}
		if (blastActive) tags.push_back({ "BLAST!", 255, 130, 80 });
		if (benchActive) tags.push_back({ "BENCH", 225, 185, 120 });
		if (wallActive) tags.push_back({ "WALL", 185, 195, 210 });

		int rightMargin = static_cast<int>(canvas.width) - 8;
		if (windMag > 1.0f) {
			// Subtle wind direction compass arrow in top-right corner
			const int cx = static_cast<int>(canvas.width) - 13;
			const int cy = kHudBarHeight / 2;
			const float rad = 7.5f;
			for (int i = 0; i < 16; ++i) {
				const float a0 = 6.283185f * i / 16.0f;
				const float a1 = 6.283185f * (i + 1) / 16.0f;
				canvas.DrawLine(
					cx + static_cast<int>(std::lround(rad * std::cos(a0))),
					cy + static_cast<int>(std::lround(rad * std::sin(a0))),
					cx + static_cast<int>(std::lround(rad * std::cos(a1))),
					cy + static_cast<int>(std::lround(rad * std::sin(a1))),
					60, 78, 98, 0, 0, false, 0, 0, static_cast<int>(canvas.width), kHudBarHeight, 0.85f);
			}
			// Screen compass: -X is right (matching Front view u = -x), +Y is up
			const float dx = -windWorld.x / windMag;
			const float dy = -windWorld.y / windMag;
			const int ax0 = cx - static_cast<int>(std::lround(dx * 5.0f));
			const int ay0 = cy - static_cast<int>(std::lround(dy * 5.0f));
			const int ax1 = cx + static_cast<int>(std::lround(dx * 6.0f));
			const int ay1 = cy + static_cast<int>(std::lround(dy * 6.0f));
			canvas.DrawLine(ax0, ay0, ax1, ay1, 110, 225, 255, 0, 0, false, 0, 0, static_cast<int>(canvas.width), kHudBarHeight, 1.0f);
			const float px = -dy, py = dx;
			canvas.DrawLine(ax1, ay1,
				cx + static_cast<int>(std::lround(dx * 2.5f + px * 3.0f)),
				cy + static_cast<int>(std::lround(dy * 2.5f + py * 3.0f)),
				110, 225, 255, 0, 0, false, 0, 0, static_cast<int>(canvas.width), kHudBarHeight, 1.0f);
			canvas.DrawLine(ax1, ay1,
				cx + static_cast<int>(std::lround(dx * 2.5f - px * 3.0f)),
				cy + static_cast<int>(std::lround(dy * 2.5f - py * 3.0f)),
				110, 225, 255, 0, 0, false, 0, 0, static_cast<int>(canvas.width), kHudBarHeight, 1.0f);
			rightMargin = static_cast<int>(canvas.width) - 28;
		}

		const int tagGap = 7 * scale;
		int tagX = rightMargin;
		for (int ti = static_cast<int>(tags.size()) - 1; ti >= 0; --ti) {
			const int tw = static_cast<int>(tags[ti].text.size()) * 6 * scale;
			tagX -= tw;
			if (tagX < cursorX + 180 * scale) break;
			DrawText5x7(canvas, tagX, textY, tags[ti].text, scale, tags[ti].r, tags[ti].g, tags[ti].b);
			tagX -= tagGap;
		}
	}

	Nif::float3 ShellPaletteColor(uint32_t shellId)
	{
		static const Nif::float3 kPalette[] = {
			{ 0.30f, 0.72f, 0.98f },
			{ 0.98f, 0.56f, 0.24f },
			{ 0.38f, 0.90f, 0.52f },
			{ 0.95f, 0.35f, 0.62f },
			{ 0.78f, 0.52f, 0.98f },
			{ 0.96f, 0.86f, 0.28f },
			{ 0.35f, 0.92f, 0.88f },
			{ 0.95f, 0.42f, 0.35f }
		};
		return kPalette[shellId % (sizeof(kPalette) / sizeof(kPalette[0]))];
	}

	Nif::float3 OutfitShellColor(uint32_t shellId, float z, float zMin, float zMax)
	{
		Nif::float3 base{ 0.36f, 0.62f, 0.86f };
		if (shellId == 0u) base = { 0.42f, 0.72f, 0.94f };       // bodice sky-blue satin
		else if (shellId == 1u) base = { 0.32f, 0.66f, 0.92f };  // lower skirt royal sky-blue
		else if (shellId == 2u) base = { 0.52f, 0.80f, 0.98f };  // upper overskirt crisp light-blue
		else if (shellId == 5u) base = { 0.46f, 0.76f, 0.96f };  // off-shoulder ruffle

		if (shellId == 1u || shellId == 2u) {
			const float span = std::max(zMax - zMin, 1e-3f);
			const float t = std::clamp((z - zMin) / span, 0.0f, 1.0f);
			const float grad = 0.74f + 0.26f * t;
			return { base.x * grad, base.y * grad, base.z * grad };
		}
		return base;
	}

	enum class ColorMode { Shell, Outfit };
	enum class ViewDir { Front, Quarter, Side, Back };
	enum class PanelKind { Front, Quarter, Side, Back, Heatmap, Crumple };

	struct RenderMeshItem
	{
		const std::vector<Nif::float3>* pos = nullptr;
		const std::vector<Nif::float3>* norm = nullptr;
		const std::vector<Nif::float3>* vertColor = nullptr;
		const std::vector<uint32_t>* triangles = nullptr;
	};

	struct OverlayPlaneMarkers
	{
		bool hasWater = false;
		float waterZ = 0.0f;
		bool hasBench = false;
		float benchZ = 0.0f;
	};

	Nif::float3 HeatmapColor(float t)
	{
		t = std::clamp(t, 0.0f, 1.0f);
		if (t < 0.25f) {
			const float k = t / 0.25f;
			return { 0.12f, 0.25f + 0.65f * k, 0.95f };
		} else if (t < 0.5f) {
			const float k = (t - 0.25f) / 0.25f;
			return { 0.12f + 0.15f * k, 0.90f, 0.95f * (1.0f - k) + 0.2f * k };
		} else if (t < 0.75f) {
			const float k = (t - 0.5f) / 0.25f;
			return { 0.27f + 0.70f * k, 0.90f, 0.20f * (1.0f - k) };
		} else {
			const float k = (t - 0.75f) / 0.25f;
			return { 0.97f, 0.90f * (1.0f - k) + 0.12f * k, 0.10f };
		}
	}

	Nif::float3 CrumpleColor(float t)
	{
		t = std::clamp(t, 0.0f, 1.0f);
		if (t < 0.33f) {
			const float k = t / 0.33f;
			return { 0.08f, std::lerp(0.14f, 0.85f, k), std::lerp(0.42f, 0.92f, k) };
		} else if (t < 0.66f) {
			const float k = (t - 0.33f) / 0.33f;
			return { std::lerp(0.08f, 0.98f, k), std::lerp(0.85f, 0.90f, k), std::lerp(0.92f, 0.15f, k) };
		} else {
			const float k = (t - 0.66f) / 0.34f;
			return { 0.98f, std::lerp(0.90f, 0.10f, k), std::lerp(0.15f, 0.10f, k) };
		}
	}

	void RenderScenePanel(
		Canvas& canvas,
		int panelX, int panelY, int panelW, int panelH,
		ViewDir view,
		const std::vector<RenderMeshItem>& meshes,
		const Nif::float3& bMin, const Nif::float3& bMax,
		const ClothOffline::ColliderRigState* colliders = nullptr,
		const OverlayPlaneMarkers* planes = nullptr)
	{
		// Panel border
		for (int x = panelX; x < panelX + panelW; ++x) {
			canvas.BlendPixel(x, panelY, 55, 62, 76, 1.0f);
			canvas.BlendPixel(x, panelY + panelH - 1, 55, 62, 76, 1.0f);
		}
		for (int y = panelY; y < panelY + panelH; ++y) {
			canvas.BlendPixel(panelX, y, 55, 62, 76, 1.0f);
			canvas.BlendPixel(panelX + panelW - 1, y, 55, 62, 76, 1.0f);
		}

		const Nif::float3 center{
			0.5f * (bMin.x + bMax.x),
			0.5f * (bMin.y + bMax.y),
			0.5f * (bMin.z + bMax.z)
		};
		const float spanX = bMax.x - bMin.x;
		const float spanY = bMax.y - bMin.y;
		const float spanZ = bMax.z - bMin.z;
		const float maxSpan = std::max({ spanX, spanY, spanZ, 10.0f });
		const float scale = 0.86f * std::min(panelW, panelH) / maxSpan;

		constexpr float kQuarterYaw = 35.0f * 3.14159265f / 180.0f;
		const float qCos = std::cos(kQuarterYaw);
		const float qSin = std::sin(kQuarterYaw);

		auto project = [&](const Nif::float3& p, int& sx, int& sy, float& depth) {
			const float dx = p.x - center.x;
			const float dy = p.y - center.y;
			float u = 0.0f, v = p.z - center.z, d = 0.0f;
			if (view == ViewDir::Front) {
				u = -dx;
				d = -dy;
			} else if (view == ViewDir::Quarter) {
				u = -dx * qCos + dy * qSin;
				d = -dx * qSin - dy * qCos;
			} else if (view == ViewDir::Back) {
				u = dx;
				d = dy;
			} else {
				u = dy;
				d = -dx;
			}
			sx = panelX + panelW / 2 + static_cast<int>(std::lround(u * scale));
			sy = panelY + panelH / 2 - static_cast<int>(std::lround(v * scale));
			depth = d;
		};

		Nif::float3 lightDir{ 0.35f, 0.75f, 0.56f };
		if (view == ViewDir::Back) lightDir = { -0.35f, -0.75f, 0.56f };
		else if (view == ViewDir::Side) lightDir = { 0.75f, 0.35f, 0.56f };
		else if (view == ViewDir::Quarter) {
			lightDir = ClothOffline::detail::SafeNormalize({ 0.35f * qCos + 0.55f * qSin, 0.75f * qCos - 0.25f * qSin, 0.56f }, { 0.5f, 0.6f, 0.56f });
		}

		for (const auto& m : meshes) {
			if (!m.pos || !m.norm || !m.vertColor || !m.triangles) continue;
			const auto& pos = *m.pos;
			const auto& norm = *m.norm;
			const auto& vertColor = *m.vertColor;
			const auto& triangles = *m.triangles;
			const uint32_t triCount = static_cast<uint32_t>(triangles.size() / 3u);
			for (uint32_t t = 0; t < triCount; ++t) {
				const uint32_t i0 = triangles[t * 3 + 0];
				const uint32_t i1 = triangles[t * 3 + 1];
				const uint32_t i2 = triangles[t * 3 + 2];
				int x0, y0, x1, y1, x2, y2;
				float z0, z1, z2;
				project(pos[i0], x0, y0, z0);
				project(pos[i1], x1, y1, z1);
				project(pos[i2], x2, y2, z2);

				auto shade = [&](uint32_t vi) -> Nif::float3 {
					const float ndl = std::abs(norm[vi].x * lightDir.x + norm[vi].y * lightDir.y + norm[vi].z * lightDir.z);
					const float lit = 0.28f + 0.72f * ndl;
					return { vertColor[vi].x * lit, vertColor[vi].y * lit, vertColor[vi].z * lit };
				};
				canvas.DrawTri2D(x0, y0, z0, x1, y1, z1, x2, y2, z2, shade(i0), shade(i1), shade(i2),
					panelX, panelY, panelX + panelW, panelY + panelH);
			}
		}

		// Translucent horizontal markers for bench seat and water plane
		if (planes && planes->hasBench) {
			int bx = 0, by = 0; float bd = 0.0f;
			project({ center.x, center.y, planes->benchZ }, bx, by, bd);
			canvas.DrawLine(panelX + 2, by, panelX + panelW - 3, by, 215, 170, 100, 0, 0, false,
				panelX + 1, panelY + 1, panelX + panelW - 1, panelY + panelH - 1, 0.55f);
			canvas.DrawLine(panelX + 2, by + 1, panelX + panelW - 3, by + 1, 180, 135, 75, 0, 0, false,
				panelX + 1, panelY + 1, panelX + panelW - 1, panelY + panelH - 1, 0.35f);
		}
		if (planes && planes->hasWater) {
			int wx = 0, wy = 0; float wd = 0.0f;
			project({ center.x, center.y, planes->waterZ }, wx, wy, wd);
			for (int y = std::max(panelY + 1, wy); y < panelY + panelH - 1; ++y) {
				const float tintA = (y <= wy + 1) ? 0.55f : 0.14f;
				const uint8_t cr = (y <= wy + 1) ? 80 : 35;
				const uint8_t cg = (y <= wy + 1) ? 200 : 140;
				const uint8_t cb = (y <= wy + 1) ? 250 : 225;
				for (int x = panelX + 1; x < panelX + panelW - 1; ++x)
					canvas.BlendPixel(x, y, cr, cg, cb, tintA);
			}
		}

		// Optional body collider capsule wireframe overlay
		if (colliders && colliders->capsuleCount > 0) {
			for (uint32_t ci = 0; ci < colliders->capsuleCount; ++ci) {
				const Nif::float3 p0{ colliders->capsules[ci].P0Radius0.x, colliders->capsules[ci].P0Radius0.y, colliders->capsules[ci].P0Radius0.z };
				const Nif::float3 p1{ colliders->capsules[ci].P1Radius1.x, colliders->capsules[ci].P1Radius1.y, colliders->capsules[ci].P1Radius1.z };
				const float r0 = colliders->capsules[ci].P0Radius0.w;
				const float r1 = colliders->capsules[ci].P1Radius1.w;
				int ax, ay, bx, by; float az, bz;
				project(p0, ax, ay, az);
				project(p1, bx, by, bz);
				canvas.DrawLine(ax, ay, bx, by, 100, 235, 160, az - r0, bz - r1, false,
					panelX + 1, panelY + 1, panelX + panelW - 1, panelY + panelH - 1);
				auto drawRing = [&](const Nif::float3& c, float rad, float cz) {
					constexpr int N = 16;
					for (int i = 0; i < N; ++i) {
						const float a0 = (6.283185f * i) / N;
						const float a1 = (6.283185f * (i + 1)) / N;
						Nif::float3 q0 = c, q1 = c;
						if (view == ViewDir::Side) { q0.y += rad * std::cos(a0); q0.z += rad * std::sin(a0); q1.y += rad * std::cos(a1); q1.z += rad * std::sin(a1); }
						else { q0.x += rad * std::cos(a0); q0.z += rad * std::sin(a0); q1.x += rad * std::cos(a1); q1.z += rad * std::sin(a1); }
						int px0, py0, px1, py1; float pz0, pz1;
						project(q0, px0, py0, pz0); project(q1, px1, py1, pz1);
						canvas.DrawLine(px0, py0, px1, py1, 70, 190, 130, cz, cz, false,
							panelX + 1, panelY + 1, panelX + panelW - 1, panelY + panelH - 1);
					}
				};
				drawRing(p0, r0, az);
				drawRing(p1, r1, bz);
			}
		}
	}

	void RenderMeshPanel(
		Canvas& canvas,
		int panelX, int panelY, int panelW, int panelH,
		ViewDir view,
		const std::vector<Nif::float3>& pos,
		const std::vector<Nif::float3>& norm,
		const std::vector<Nif::float3>& vertColor,
		const std::vector<uint32_t>& triangles,
		const Nif::float3& bMin, const Nif::float3& bMax,
		const ClothOffline::ColliderRigState* colliders = nullptr)
	{
		std::vector<RenderMeshItem> items{ { &pos, &norm, &vertColor, &triangles } };
		RenderScenePanel(canvas, panelX, panelY, panelW, panelH, view, items, bMin, bMax, colliders, nullptr);
	}

	struct OrbitCamera
	{
		float yawDeg = 32.0f;
		float pitchDeg = 8.0f;
		float zoom = 1.0f;
		float panX = 0.0f;
		float panY = 0.0f;

		void Reset()
		{
			yawDeg = 32.0f;
			pitchDeg = 8.0f;
			zoom = 1.0f;
			panX = 0.0f;
			panY = 0.0f;
		}
	};

	void RenderScenePanelOrbit(
		Canvas& canvas,
		int panelX, int panelY, int panelW, int panelH,
		const OrbitCamera& cam,
		const std::vector<RenderMeshItem>& meshes,
		const Nif::float3& bMin, const Nif::float3& bMax,
		const ClothOffline::ColliderRigState* colliders = nullptr,
		const OverlayPlaneMarkers* planes = nullptr)
	{
		if (panelW <= 4 || panelH <= 4) return;
		canvas.StrokeRect(panelX, panelY, panelX + panelW, panelY + panelH, 55, 62, 76);

		constexpr float kDeg2Rad = 3.14159265f / 180.0f;
		const float yaw = cam.yawDeg * kDeg2Rad;
		const float pitch = std::clamp(cam.pitchDeg, -75.0f, 75.0f) * kDeg2Rad;
		const float cy = std::cos(yaw), sy = std::sin(yaw);
		const float cp = std::cos(pitch), sp = std::sin(pitch);

		const Nif::float3 right{ -cy, sy, 0.0f };
		const Nif::float3 up{ -sy * sp, -cy * sp, cp };
		const Nif::float3 forward{ -sy * cp, -cy * cp, -sp };

		const Nif::float3 center{
			0.5f * (bMin.x + bMax.x),
			0.5f * (bMin.y + bMax.y),
			0.5f * (bMin.z + bMax.z)
		};
		const float spanX = bMax.x - bMin.x;
		const float spanY = bMax.y - bMin.y;
		const float spanZ = bMax.z - bMin.z;
		const float maxSpan = std::max({ spanX, spanY, spanZ, 10.0f });
		const float scale = (0.86f * static_cast<float>(std::min(panelW, panelH)) / maxSpan) * std::clamp(cam.zoom, 0.4f, 3.0f);

		const Nif::float3 target{
			center.x - right.x * cam.panX - up.x * cam.panY,
			center.y - right.y * cam.panX - up.y * cam.panY,
			center.z - right.z * cam.panX - up.z * cam.panY
		};

		auto project = [&](const Nif::float3& p, int& sx, int& sy, float& depth) {
			const Nif::float3 rel = ClothOffline::detail::Sub3(p, target);
			const float u = ClothOffline::detail::Dot3(rel, right);
			const float v = ClothOffline::detail::Dot3(rel, up);
			const float d = ClothOffline::detail::Dot3(rel, forward);
			sx = panelX + panelW / 2 + static_cast<int>(std::lround(u * scale));
			sy = panelY + panelH / 2 - static_cast<int>(std::lround(v * scale));
			depth = d;
		};

		const Nif::float3 lightDir = ClothOffline::detail::SafeNormalize({
			-forward.x * 0.85f + right.x * 0.35f + up.x * 0.45f,
			-forward.y * 0.85f + right.y * 0.35f + up.y * 0.45f,
			-forward.z * 0.85f + right.z * 0.35f + up.z * 0.45f
		}, { 0.35f, 0.75f, 0.56f });

		for (const auto& m : meshes) {
			if (!m.pos || !m.norm || !m.vertColor || !m.triangles) continue;
			const auto& pos = *m.pos;
			const auto& norm = *m.norm;
			const auto& vertColor = *m.vertColor;
			const auto& triangles = *m.triangles;
			const uint32_t triCount = static_cast<uint32_t>(triangles.size() / 3u);
			for (uint32_t t = 0; t < triCount; ++t) {
				const uint32_t i0 = triangles[t * 3 + 0];
				const uint32_t i1 = triangles[t * 3 + 1];
				const uint32_t i2 = triangles[t * 3 + 2];
				int x0, y0, x1, y1, x2, y2;
				float z0, z1, z2;
				project(pos[i0], x0, y0, z0);
				project(pos[i1], x1, y1, z1);
				project(pos[i2], x2, y2, z2);

				auto shade = [&](uint32_t vi) -> Nif::float3 {
					const float ndl = std::abs(norm[vi].x * lightDir.x + norm[vi].y * lightDir.y + norm[vi].z * lightDir.z);
					const float lit = 0.28f + 0.72f * ndl;
					return { vertColor[vi].x * lit, vertColor[vi].y * lit, vertColor[vi].z * lit };
				};
				canvas.DrawTri2D(x0, y0, z0, x1, y1, z1, x2, y2, z2, shade(i0), shade(i1), shade(i2),
					panelX + 1, panelY + 1, panelX + panelW - 1, panelY + panelH - 1);
			}
		}

		auto drawHorizGrid = [&](float planeZ, float halfSpan, uint8_t r, uint8_t g, uint8_t b, float alpha) {
			constexpr int kSteps = 4;
			for (int i = -kSteps; i <= kSteps; ++i) {
				const float off = (static_cast<float>(i) / static_cast<float>(kSteps)) * halfSpan;
				int x0, y0, x1, y1; float d0, d1;
				project({ center.x - halfSpan, center.y + off, planeZ }, x0, y0, d0);
				project({ center.x + halfSpan, center.y + off, planeZ }, x1, y1, d1);
				canvas.DrawLine(x0, y0, x1, y1, r, g, b, 0, 0, false,
					panelX + 1, panelY + 1, panelX + panelW - 1, panelY + panelH - 1, alpha);
				project({ center.x + off, center.y - halfSpan, planeZ }, x0, y0, d0);
				project({ center.x + off, center.y + halfSpan, planeZ }, x1, y1, d1);
				canvas.DrawLine(x0, y0, x1, y1, r, g, b, 0, 0, false,
					panelX + 1, panelY + 1, panelX + panelW - 1, panelY + panelH - 1, alpha);
			}
		};

		if (planes && planes->hasBench) {
			int bx = 0, by = 0; float bd = 0.0f;
			project({ center.x, center.y, planes->benchZ }, bx, by, bd);
			drawHorizGrid(planes->benchZ, 34.0f, 215, 170, 100, 0.55f);
			canvas.DrawLine(panelX + 2, by, panelX + panelW - 3, by, 215, 170, 100, 0, 0, false,
				panelX + 1, panelY + 1, panelX + panelW - 1, panelY + panelH - 1, 0.45f);
		}
		if (planes && planes->hasWater) {
			int wx = 0, wy = 0; float wd = 0.0f;
			project({ center.x, center.y, planes->waterZ }, wx, wy, wd);
			for (int y = std::max(panelY + 1, wy); y < panelY + panelH - 1; ++y) {
				const float tintA = (y <= wy + 1) ? 0.42f : 0.13f;
				const uint8_t cr = (y <= wy + 1) ? 80 : 35;
				const uint8_t cg = (y <= wy + 1) ? 200 : 140;
				const uint8_t cb = (y <= wy + 1) ? 250 : 225;
				for (int x = panelX + 1; x < panelX + panelW - 1; ++x)
					canvas.BlendPixel(x, y, cr, cg, cb, tintA);
			}
			drawHorizGrid(planes->waterZ, 42.0f, 80, 210, 255, 0.65f);
		}

		if (colliders && colliders->capsuleCount > 0) {
			for (uint32_t ci = 0; ci < colliders->capsuleCount; ++ci) {
				const Nif::float3 p0{ colliders->capsules[ci].P0Radius0.x, colliders->capsules[ci].P0Radius0.y, colliders->capsules[ci].P0Radius0.z };
				const Nif::float3 p1{ colliders->capsules[ci].P1Radius1.x, colliders->capsules[ci].P1Radius1.y, colliders->capsules[ci].P1Radius1.z };
				const float r0 = colliders->capsules[ci].P0Radius0.w;
				const float r1 = colliders->capsules[ci].P1Radius1.w;
				int ax, ay, bx, by; float az, bz;
				project(p0, ax, ay, az);
				project(p1, bx, by, bz);
				canvas.DrawLine(ax, ay, bx, by, 100, 235, 160, az - r0, bz - r1, false,
					panelX + 1, panelY + 1, panelX + panelW - 1, panelY + panelH - 1);

				const Nif::float3 axis = ClothOffline::detail::SafeNormalize(ClothOffline::detail::Sub3(p1, p0), { 0.0f, 0.0f, 1.0f });
				const Nif::float3 ref = (std::abs(axis.z) < 0.9f) ? Nif::float3{ 0.0f, 0.0f, 1.0f } : Nif::float3{ 1.0f, 0.0f, 0.0f };
				const Nif::float3 uAxis = ClothOffline::detail::SafeNormalize(ClothOffline::detail::Cross3(axis, ref), { 1.0f, 0.0f, 0.0f });
				const Nif::float3 vAxis = ClothOffline::detail::SafeNormalize(ClothOffline::detail::Cross3(axis, uAxis), { 0.0f, 1.0f, 0.0f });

				auto drawRingBasis = [&](const Nif::float3& c, float rad, const Nif::float3& bU, const Nif::float3& bV, float cz, uint8_t cr, uint8_t cg, uint8_t cb) {
					constexpr int N = 16;
					for (int i = 0; i < N; ++i) {
						const float a0 = (6.283185f * i) / N;
						const float a1 = (6.283185f * (i + 1)) / N;
						const Nif::float3 q0{
							c.x + rad * (bU.x * std::cos(a0) + bV.x * std::sin(a0)),
							c.y + rad * (bU.y * std::cos(a0) + bV.y * std::sin(a0)),
							c.z + rad * (bU.z * std::cos(a0) + bV.z * std::sin(a0))
						};
						const Nif::float3 q1{
							c.x + rad * (bU.x * std::cos(a1) + bV.x * std::sin(a1)),
							c.y + rad * (bU.y * std::cos(a1) + bV.y * std::sin(a1)),
							c.z + rad * (bU.z * std::cos(a1) + bV.z * std::sin(a1))
						};
						int px0, py0, px1, py1; float pz0, pz1;
						project(q0, px0, py0, pz0);
						project(q1, px1, py1, pz1);
						canvas.DrawLine(px0, py0, px1, py1, cr, cg, cb, cz, cz, false,
							panelX + 1, panelY + 1, panelX + panelW - 1, panelY + panelH - 1, 0.65f);
					}
				};
				drawRingBasis(p0, r0, right, up, az, 70, 190, 130);
				drawRingBasis(p1, r1, right, up, bz, 70, 190, 130);
				drawRingBasis(p0, r0, uAxis, vAxis, az, 60, 165, 115);
				drawRingBasis(p1, r1, uAxis, vAxis, bz, 60, 165, 115);
			}
		}
	}

	// =========================================================================
	// D3D11 Compute Helper + Custom HLSL Include Handler
	// =========================================================================
	class ShaderIncludeHandler final : public ID3DInclude
	{
	public:
		explicit ShaderIncludeHandler(std::filesystem::path shaderRoot) : root_(std::move(shaderRoot)) {}

		HRESULT __stdcall Open(D3D_INCLUDE_TYPE, LPCSTR pFileName, LPCVOID, LPCVOID* ppData, UINT* pBytes) override
		{
			std::filesystem::path candidate = root_ / pFileName;
			if (!std::filesystem::exists(candidate)) {
				candidate = root_ / "ClothSimulation" / pFileName;
			}
			if (!std::filesystem::exists(candidate)) {
				const auto repoRoot = root_.parent_path().parent_path().parent_path();
				const std::string_view req(pFileName);
				candidate = repoRoot / "package" / "Shaders" / pFileName;
				if (!std::filesystem::exists(candidate) && req.starts_with("ORGModuleServices/")) {
					candidate = repoRoot / "extern" / "ORGModuleServices" / "shaders" / req.substr(sizeof("ORGModuleServices/") - 1);
				}
			}
			std::ifstream in(candidate, std::ios::binary | std::ios::ate);
			if (!in.is_open()) return E_FAIL;
			const std::streamsize sz = in.tellg();
			if (sz <= 0) return E_FAIL;
			in.seekg(0, std::ios::beg);
			char* buf = new char[static_cast<size_t>(sz)];
			if (!in.read(buf, sz)) { delete[] buf; return E_FAIL; }
			*ppData = buf;
			*pBytes = static_cast<UINT>(sz);
			return S_OK;
		}

		HRESULT __stdcall Close(LPCVOID pData) override
		{
			delete[] static_cast<const char*>(pData);
			return S_OK;
		}

	private:
		std::filesystem::path root_;
	};

	bool CompileComputeShader(
		ID3D11Device* device,
		const std::filesystem::path& shaderPath,
		const std::filesystem::path& shaderRoot,
		ComPtr<ID3D11ComputeShader>& outCS,
		std::string& outErr)
	{
		ShaderIncludeHandler inc(shaderRoot);
		ComPtr<ID3DBlob> code, errs;
		const UINT flags = D3DCOMPILE_ENABLE_STRICTNESS | D3DCOMPILE_OPTIMIZATION_LEVEL3;
		HRESULT hr = D3DCompileFromFile(shaderPath.c_str(), nullptr, &inc, "main", "cs_5_0", flags, 0, &code, &errs);
		if (FAILED(hr)) {
			outErr = "Shader compile failed (" + shaderPath.string() + "): ";
			if (errs) outErr += std::string(static_cast<const char*>(errs->GetBufferPointer()), errs->GetBufferSize());
			return false;
		}
		hr = device->CreateComputeShader(code->GetBufferPointer(), code->GetBufferSize(), nullptr, &outCS);
		if (FAILED(hr)) { outErr = "CreateComputeShader failed"; return false; }
		return true;
	}

	template <typename T>
	bool CreateStructuredBuffer(
		ID3D11Device* device,
		const T* initData,
		size_t count,
		bool uav,
		bool dynamicCpuWrite,
		ComPtr<ID3D11Buffer>& outBuf,
		ComPtr<ID3D11ShaderResourceView>& outSrv,
		ComPtr<ID3D11UnorderedAccessView>& outUav)
	{
		if (count == 0) return false;
		D3D11_BUFFER_DESC desc{};
		desc.ByteWidth = static_cast<UINT>(count * sizeof(T));
		desc.MiscFlags = D3D11_RESOURCE_MISC_BUFFER_STRUCTURED;
		desc.StructureByteStride = sizeof(T);
		if (dynamicCpuWrite) {
			desc.Usage = D3D11_USAGE_DYNAMIC;
			desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
			desc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
		} else if (uav) {
			desc.Usage = D3D11_USAGE_DEFAULT;
			desc.BindFlags = D3D11_BIND_SHADER_RESOURCE | D3D11_BIND_UNORDERED_ACCESS;
		} else {
			desc.Usage = D3D11_USAGE_IMMUTABLE;
			desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
		}
		D3D11_SUBRESOURCE_DATA init{};
		init.pSysMem = initData;
		if (FAILED(device->CreateBuffer(&desc, initData ? &init : nullptr, &outBuf)))
			return false;

		D3D11_SHADER_RESOURCE_VIEW_DESC srvDesc{};
		srvDesc.Format = DXGI_FORMAT_UNKNOWN;
		srvDesc.ViewDimension = D3D11_SRV_DIMENSION_BUFFER;
		srvDesc.Buffer.NumElements = static_cast<UINT>(count);
		if (FAILED(device->CreateShaderResourceView(outBuf.Get(), &srvDesc, &outSrv)))
			return false;

		if (uav) {
			D3D11_UNORDERED_ACCESS_VIEW_DESC uavDesc{};
			uavDesc.Format = DXGI_FORMAT_UNKNOWN;
			uavDesc.ViewDimension = D3D11_UAV_DIMENSION_BUFFER;
			uavDesc.Buffer.NumElements = static_cast<UINT>(count);
			if (FAILED(device->CreateUnorderedAccessView(outBuf.Get(), &uavDesc, &outUav)))
				return false;
		}
		return true;
	}

	template <typename T>
	bool ReadbackBuffer(ID3D11Device* device, ID3D11DeviceContext* ctx, ID3D11Buffer* src, size_t count, std::vector<T>& out)
	{
		if (!src || count == 0) return false;
		D3D11_BUFFER_DESC desc{};
		desc.ByteWidth = static_cast<UINT>(count * sizeof(T));
		desc.Usage = D3D11_USAGE_STAGING;
		desc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
		ComPtr<ID3D11Buffer> stg;
		if (FAILED(device->CreateBuffer(&desc, nullptr, &stg))) return false;
		ctx->CopyResource(stg.Get(), src);
		D3D11_MAPPED_SUBRESOURCE mapped{};
		if (FAILED(ctx->Map(stg.Get(), 0, D3D11_MAP_READ, 0, &mapped))) return false;
		out.resize(count);
		std::memcpy(out.data(), mapped.pData, count * sizeof(T));
		ctx->Unmap(stg.Get(), 0);
		return true;
	}

	void PackTransform3x4(const Nif::Transform& xf, Nif::float4 outRows[3])
	{
		const float s = xf.scale;
		outRows[0] = { s * xf.rotate[0][0], s * xf.rotate[0][1], s * xf.rotate[0][2], xf.translate.x };
		outRows[1] = { s * xf.rotate[1][0], s * xf.rotate[1][1], s * xf.rotate[1][2], xf.translate.y };
		outRows[2] = { s * xf.rotate[2][0], s * xf.rotate[2][1], s * xf.rotate[2][2], xf.translate.z };
	}

	Nif::Transform MakeYawTransform(float radians, Nif::float3 translate = { 0, 0, 0 })
	{
		Nif::Transform t{};
		const float c = std::cos(radians), s = std::sin(radians);
		t.rotate[0][0] = c;  t.rotate[0][1] = -s; t.rotate[0][2] = 0.0f;
		t.rotate[1][0] = s;  t.rotate[1][1] = c;  t.rotate[1][2] = 0.0f;
		t.rotate[2][0] = 0.0f; t.rotate[2][1] = 0.0f; t.rotate[2][2] = 1.0f;
		t.translate = translate;
		return t;
	}

	Nif::Transform MakePitchTransform(float radians)
	{
		Nif::Transform t{};
		const float c = std::cos(radians), s = std::sin(radians);
		t.rotate[0][0] = 1.0f; t.rotate[0][1] = 0.0f; t.rotate[0][2] = 0.0f;
		t.rotate[1][0] = 0.0f; t.rotate[1][1] = c;    t.rotate[1][2] = -s;
		t.rotate[2][0] = 0.0f; t.rotate[2][1] = s;    t.rotate[2][2] = c;
		return t;
	}

	// =========================================================================
	// Path Resolution Helpers
	// =========================================================================
	std::filesystem::path FindRepoRoot()
	{
		std::vector<std::filesystem::path> starts = {
			std::filesystem::current_path(),
			std::filesystem::path("c:/Users/Yupen/Sources/skyrim-community-shaders/build/wt-cloth")
		};
		for (auto cur : starts) {
			for (int i = 0; i < 6; ++i) {
				if (std::filesystem::exists(cur / "features" / "Cloth Simulation" / "Shaders" / "ClothSimulation" / "ClothCommon.hlsli"))
					return cur;
				if (!cur.has_parent_path()) break;
				cur = cur.parent_path();
			}
		}
		return std::filesystem::path("c:/Users/Yupen/Sources/skyrim-community-shaders/build/wt-cloth");
	}

	std::filesystem::path TryResolveModRelativePath(const std::filesystem::path& nifPath, std::string_view relPath)
	{
		if (relPath.empty()) return {};
		std::filesystem::path p(relPath);
		if (p.is_absolute() && std::filesystem::exists(p)) return p;

		std::string s = nifPath.string();
		std::string low = ClothOffline::detail::ToLowerCopy(s);
		size_t meshesPos = low.rfind("\\meshes\\");
		if (meshesPos == std::string::npos) meshesPos = low.rfind("/meshes/");
		if (meshesPos != std::string::npos) {
			std::filesystem::path modRoot = std::filesystem::path(s.substr(0, meshesPos));
			std::string cleanRel(relPath);
			std::replace(cleanRel.begin(), cleanRel.end(), '/', '\\');
			std::filesystem::path cand = modRoot / cleanRel;
			if (std::filesystem::exists(cand)) return cand;
			cand = modRoot / "meshes" / cleanRel;
			if (std::filesystem::exists(cand)) return cand;
		}
		return {};
	}

	// =========================================================================
	// Skinned Extra Mesh (body / rigid outfit shapes rendered on CPU)
	// =========================================================================
	struct SkinnedExtraMesh
	{
		std::string name;
		const Nif::ShapeData* shape = nullptr;
		std::vector<ClothOffline::RenderRestVertexGPU> verts;
		std::vector<uint32_t> triangles;
		std::vector<std::string> boneLowerNames;
		std::vector<Nif::Transform> boneInvS2B;
		Nif::float3 tint{ 0.86f, 0.74f, 0.66f };

		std::vector<Nif::float3> curPos;
		std::vector<Nif::float3> curNorm;
		std::vector<Nif::float3> curColor;
	};

	bool BuildSkinnedExtraMesh(const Nif::ShapeData& shape, const Nif::float3& tint, SkinnedExtraMesh& out, std::string& outErr)
	{
		out = SkinnedExtraMesh{};
		out.name = shape.name;
		out.shape = &shape;
		out.tint = tint;

		ClothOffline::CookConfig cfg{};
		std::vector<ClothOffline::float2> uvs;
		std::vector<bool> bCloth, bPin;
		std::vector<float> wCloth, wPin;
		std::vector<ClothOffline::float4> maskSamp;
		bool useMask = false, anyCloth = false, anyPin = false;
		if (!ClothOffline::DecodeShapeVertices(shape, cfg, out.verts, uvs, out.triangles, bCloth, bPin, wCloth, wPin, maskSamp, useMask, anyCloth, anyPin, outErr))
			return false;

		out.boneLowerNames.resize(shape.bones.size());
		out.boneInvS2B.resize(shape.bones.size());
		for (size_t b = 0; b < shape.bones.size(); ++b) {
			out.boneLowerNames[b] = ClothOffline::detail::ToLowerCopy(
				ClothOffline::detail::StripSmpAutoRenamePrefix(shape.bones[b].name));
			out.boneInvS2B[b] = shape.bones[b].skinToBone.Invert();
		}

		const size_t vc = out.verts.size();
		out.curPos.resize(vc);
		out.curNorm.resize(vc);
		out.curColor.assign(vc, tint);
		return true;
	}

	struct alignas(16) SelfColScratchGPU
	{
		Nif::float4 Pos;
		Nif::float4 Vel;
	};
	static_assert(sizeof(SelfColScratchGPU) == 32);

	inline void ApplyDisplayYawToScene(
		float yawRad,
		const Nif::float3& pivot,
		std::vector<Nif::float3>& renderPos,
		std::vector<Nif::float3>& renderNorm,
		std::vector<SkinnedExtraMesh>& extraMeshes,
		ClothOffline::ColliderRigState& colliders,
		std::vector<Nif::float3>& outRenderPos,
		std::vector<Nif::float3>& outRenderNorm,
		std::vector<SkinnedExtraMesh>& outExtraMeshes,
		ClothOffline::ColliderRigState& outColliders)
	{
		const float cy = std::cos(yawRad);
		const float sy = std::sin(yawRad);
		auto rotPt = [&](const Nif::float3& p) -> Nif::float3 {
			const float dx = p.x - pivot.x;
			const float dy = p.y - pivot.y;
			return { pivot.x + dx * cy - dy * sy, pivot.y + dx * sy + dy * cy, p.z };
		};
		auto rotDir = [&](const Nif::float3& d) -> Nif::float3 {
			return { d.x * cy - d.y * sy, d.x * sy + d.y * cy, d.z };
		};

		outRenderPos.resize(renderPos.size());
		for (size_t i = 0; i < renderPos.size(); ++i) outRenderPos[i] = rotPt(renderPos[i]);
		outRenderNorm.resize(renderNorm.size());
		for (size_t i = 0; i < renderNorm.size(); ++i) outRenderNorm[i] = rotDir(renderNorm[i]);

		outExtraMeshes.resize(extraMeshes.size());
		for (size_t m = 0; m < extraMeshes.size(); ++m) {
			outExtraMeshes[m].triangles = extraMeshes[m].triangles;
			outExtraMeshes[m].curColor = extraMeshes[m].curColor;
			outExtraMeshes[m].curPos.resize(extraMeshes[m].curPos.size());
			for (size_t i = 0; i < extraMeshes[m].curPos.size(); ++i)
				outExtraMeshes[m].curPos[i] = rotPt(extraMeshes[m].curPos[i]);
			outExtraMeshes[m].curNorm.resize(extraMeshes[m].curNorm.size());
			for (size_t i = 0; i < extraMeshes[m].curNorm.size(); ++i)
				outExtraMeshes[m].curNorm[i] = rotDir(extraMeshes[m].curNorm[i]);
		}

		outColliders = colliders;
		for (uint32_t ci = 0; ci < outColliders.capsuleCount; ++ci) {
			auto& cap = outColliders.capsules[ci];
			const Nif::float3 p0 = rotPt({ cap.P0Radius0.x, cap.P0Radius0.y, cap.P0Radius0.z });
			const Nif::float3 p1 = rotPt({ cap.P1Radius1.x, cap.P1Radius1.y, cap.P1Radius1.z });
			cap.P0Radius0 = { p0.x, p0.y, p0.z, cap.P0Radius0.w };
			cap.P1Radius1 = { p1.x, p1.y, p1.z, cap.P1Radius1.w };
		}
	}

	// =========================================================================
	// Skeleton Pose Evaluator (idle / wind / walk / run / sprint_spin180 / sit / crouch / showcase / turn180)
	// =========================================================================
	struct ScenarioEvalResult
	{
		Nif::Transform rootWorld{};
		float rootYawRad = 0.0f;
		Nif::float3 windWorld{ 0.0f, 0.0f, 0.0f };
		float windGust = 0.0f;
		bool sittingOrSneaking = false;
		bool hasAutoSeatPlane = false;
		float autoSeatPlaneZ = -1e5f;
		bool hasAutoBlast = false;
		float autoBlastStrength = 0.0f;
		Nif::float3 autoBlastDir{ 0.0f, -1.0f, 0.25f };
		int autoBlastAge = 0;
		std::string phaseLabel;
	};

	struct SkeletonPoseState
	{
		Nif::Transform rootWorld{};
		std::unordered_map<std::string, Nif::Transform> bindActorLocal;
		std::unordered_map<std::string, Nif::Transform> curActorLocal;
		std::unordered_map<std::string, int32_t> nodeBlockByLowerName;
		const Nif::NifFile* skelNif = nullptr;
		float stridePhase = 0.0f;

		std::vector<std::string> comChain;
		std::vector<std::string> spineChain;
		std::vector<std::string> lThighChain, lCalfChain;
		std::vector<std::string> rThighChain, rCalfChain;
		std::vector<std::string> lUpperArmChain, lForearmChain;
		std::vector<std::string> rUpperArmChain, rForearmChain;

		std::vector<std::string> CollectDescendantKeys(const char* rootBoneName) const
		{
			std::vector<std::string> keys;
			if (!skelNif) return keys;
			auto it = nodeBlockByLowerName.find(ClothOffline::detail::ToLowerCopy(rootBoneName));
			if (it == nodeBlockByLowerName.end()) return keys;
			std::vector<int32_t> q{ it->second };
			std::unordered_set<int32_t> seen{ it->second };
			for (size_t qi = 0; qi < q.size(); ++qi) {
				auto nit = skelNif->nodes.find(q[qi]);
				if (nit == skelNif->nodes.end()) continue;
				if (!nit->second.name.empty())
					keys.push_back(ClothOffline::detail::ToLowerCopy(nit->second.name));
				for (int32_t c : nit->second.childRefs) {
					if (skelNif->nodes.contains(c) && seen.insert(c).second)
						q.push_back(c);
				}
			}
			return keys;
		}

		void Init(const Nif::NifFile& skel)
		{
			skelNif = &skel;
			stridePhase = 0.0f;
			rootWorld = Nif::Transform{};
			bindActorLocal.clear();
			nodeBlockByLowerName.clear();
			for (const auto& [idx, nd] : skel.nodes) {
				if (!nd.name.empty()) {
					const std::string lname = ClothOffline::detail::ToLowerCopy(nd.name);
					bindActorLocal[lname] = nd.worldTransform;
					nodeBlockByLowerName.try_emplace(lname, idx);
				}
			}
			curActorLocal = bindActorLocal;

			comChain = CollectDescendantKeys("NPC COM [COM ]");
			if (comChain.empty()) comChain = CollectDescendantKeys("NPC Pelvis [Pelv]");
			spineChain = CollectDescendantKeys("NPC Spine [Spn0]");
			lThighChain = CollectDescendantKeys("NPC L Thigh [LThg]");
			lCalfChain = CollectDescendantKeys("NPC L Calf [LClf]");
			rThighChain = CollectDescendantKeys("NPC R Thigh [RThg]");
			rCalfChain = CollectDescendantKeys("NPC R Calf [RClf]");
			lUpperArmChain = CollectDescendantKeys("NPC L UpperArm [LUar]");
			lForearmChain = CollectDescendantKeys("NPC L Forearm [LLar]");
			rUpperArmChain = CollectDescendantKeys("NPC R UpperArm [RUar]");
			rForearmChain = CollectDescendantKeys("NPC R Forearm [RLar]");
		}

		void EvaluateScenario(std::string_view scenario, uint32_t frame, float dt, ScenarioEvalResult& out)
		{
			curActorLocal = bindActorLocal;
			out = ScenarioEvalResult{};

			constexpr float kPi = 3.14159265f;
			constexpr float kDeg2Rad = kPi / 180.0f;
			const float t = static_cast<float>(frame) * dt;

			auto smoothstep01 = [](float a, float b, float x) -> float {
				const float u = std::clamp((x - a) / std::max(b - a, 1e-4f), 0.0f, 1.0f);
				return u * u * (3.0f - 2.0f * u);
			};

			auto getBindPos = [&](const char* name) -> Nif::float3 {
				auto it = bindActorLocal.find(ClothOffline::detail::ToLowerCopy(name));
				return it != bindActorLocal.end() ? it->second.translate : Nif::float3{};
			};

			auto rotateChainAroundPivot = [&](const std::vector<std::string>& boneKeys, const Nif::float3& pivot, float pitchRad) {
				if (std::abs(pitchRad) < 1e-6f) return;
				Nif::Transform tp{}; tp.translate = pivot;
				Nif::Transform tm{}; tm.translate = { -pivot.x, -pivot.y, -pivot.z };
				const Nif::Transform rot = tp * MakePitchTransform(pitchRad) * tm;
				for (const auto& bk : boneKeys) {
					auto it = curActorLocal.find(bk);
					if (it != curActorLocal.end())
						it->second = rot * it->second;
				}
			};

			auto applyPelvisDelta = [&](const Nif::float3& delta) {
				if (std::abs(delta.x) < 1e-6f && std::abs(delta.y) < 1e-6f && std::abs(delta.z) < 1e-6f)
					return;
				Nif::Transform pd{};
				pd.translate = delta;
				if (!comChain.empty()) {
					for (const auto& bk : comChain) {
						auto it = curActorLocal.find(bk);
						if (it != curActorLocal.end())
							it->second = pd * it->second;
					}
				} else {
					for (auto& [lname, xf] : curActorLocal) {
						if (lname.find("root") == std::string::npos)
							xf = pd * xf;
					}
				}
			};

			auto applyLimbPose = [&](
				float lThighDeg, float rThighDeg, float lKneeDeg, float rKneeDeg,
				float lArmDeg, float rArmDeg, float lElbowDeg, float rElbowDeg,
				float spineForwardDeg, const Nif::float3& pelvisDeltaVec) {
				// Apply distal-to-proximal around bind pivots, then translate COM/pelvis at the end
				rotateChainAroundPivot(lCalfChain, getBindPos("NPC L Calf [LClf]"), lKneeDeg * kDeg2Rad);
				rotateChainAroundPivot(lThighChain, getBindPos("NPC L Thigh [LThg]"), lThighDeg * kDeg2Rad);

				rotateChainAroundPivot(rCalfChain, getBindPos("NPC R Calf [RClf]"), rKneeDeg * kDeg2Rad);
				rotateChainAroundPivot(rThighChain, getBindPos("NPC R Thigh [RThg]"), rThighDeg * kDeg2Rad);

				rotateChainAroundPivot(lForearmChain, getBindPos("NPC L Forearm [LLar]"), lElbowDeg * kDeg2Rad);
				rotateChainAroundPivot(lUpperArmChain, getBindPos("NPC L UpperArm [LUar]"), lArmDeg * kDeg2Rad);

				rotateChainAroundPivot(rForearmChain, getBindPos("NPC R Forearm [RLar]"), rElbowDeg * kDeg2Rad);
				rotateChainAroundPivot(rUpperArmChain, getBindPos("NPC R UpperArm [RUar]"), rArmDeg * kDeg2Rad);

				// Spine points +Z, so negative X-pitch leans the torso forward toward +Y
				rotateChainAroundPivot(spineChain, getBindPos("NPC Spine [Spn0]"), -spineForwardDeg * kDeg2Rad);

				applyPelvisDelta(pelvisDeltaVec);
			};

			if (scenario == "idle" || scenario == "wind") {
				const float breathDeg = 1.4f * std::sin(2.0f * kPi * 0.35f * t);
				const float swayX = (scenario == "idle") ? (0.55f * std::sin(2.0f * kPi * 0.25f * t)) : 0.0f;
				applyLimbPose(0, 0, 0, 0, 2.0f, 2.0f, 8.0f, 8.0f, breathDeg, { swayX, 0.0f, 0.0f });
				out.rootWorld = Nif::Transform{};
				if (scenario == "wind") {
					const float ang = t * 0.6f;
					out.windWorld = { std::cos(ang) * 320.0f, std::sin(ang) * 320.0f, 0.0f };
					out.windGust = 0.45f;
					out.phaseLabel = "WIND";
				} else {
					out.phaseLabel = "IDLE";
				}
				return;
			}

			if (scenario == "turn180") {
				// Realistic in-game in-place capsule/root 180-degree turn (repeating 110-frame cycle)
				const uint32_t cf = frame % 110u;
				float yaw = 0.0f;
				float yawRate = 0.0f;
				if (cf >= 20u && cf < 44u) {
					const float u = smoothstep01(20.0f, 44.0f, static_cast<float>(cf));
					yaw = u * kPi;
					yawRate = 1.0f;
				} else if (cf >= 44u && cf < 65u) {
					yaw = kPi;
				} else if (cf >= 65u && cf < 89u) {
					const float u = smoothstep01(65.0f, 89.0f, static_cast<float>(cf));
					yaw = (1.0f - u) * kPi;
					yawRate = -1.0f;
				}
				const float breathDeg = 1.2f * std::sin(2.0f * kPi * 0.35f * t);
				const float stepShift = 0.65f * std::sin(yaw);
				applyLimbPose(
					4.0f * std::sin(yaw), -4.0f * std::sin(yaw),
					-6.0f * std::abs(yawRate), -6.0f * std::abs(yawRate),
					4.0f * yawRate, -4.0f * yawRate,
					10.0f, 10.0f,
					breathDeg + 2.0f * std::abs(yawRate),
					{ stepShift, 0.0f, -0.5f * std::abs(std::sin(yaw)) });
				rootWorld = MakeYawTransform(yaw);
				out.rootWorld = rootWorld;
				out.rootYawRad = yaw;
				out.phaseLabel = "TURN 180";
				return;
			}

			if (scenario == "walk" || scenario == "run" || scenario == "sprint_spin180") {
				const bool isRun = (scenario == "run");
				const bool isSprint = (scenario == "sprint_spin180");
				const float freq = isSprint ? 2.4f : (isRun ? 2.2f : 1.55f);
				const float phase = 2.0f * kPi * freq * t;

				const float thighAmp = isSprint ? 32.0f : (isRun ? 36.0f : 25.0f);
				const float kneeAmp = isSprint ? 45.0f : (isRun ? 55.0f : 35.0f);
				const float armAmp = isSprint ? 34.0f : (isRun ? 32.0f : 18.0f);
				const float elbowBase = (isSprint || isRun) ? 38.0f : 12.0f;
				const float spineLean = isSprint ? 10.0f : (isRun ? 8.0f : 2.0f);
				const float bobAmp = isSprint ? 2.4f : (isRun ? 2.6f : 1.8f);
				const float swayAmp = isSprint ? 1.5f : (isRun ? 1.4f : 1.2f);

				const float s = std::sin(phase);
				const float c = std::cos(phase);
				const float lThigh = thighAmp * s;
				const float rThigh = -thighAmp * s;
				const float lKnee = -0.5f * kneeAmp * (1.0f - c);
				const float rKnee = -0.5f * kneeAmp * (1.0f + c);
				const float lArm = -armAmp * s;
				const float rArm = armAmp * s;
				const float lElbow = elbowBase + 0.3f * armAmp * (1.0f - s);
				const float rElbow = elbowBase + 0.3f * armAmp * (1.0f + s);

				applyLimbPose(lThigh, rThigh, lKnee, rKnee, lArm, rArm, lElbow, rElbow, spineLean,
					{ swayAmp * s, 0.0f, bobAmp * std::sin(2.0f * phase) });

				float yaw = 0.0f;
				if (isSprint) {
					// Looping smooth 180-degree turns every 90 frames (frames 28..44)
					const uint32_t cycle = frame / 90u;
					const uint32_t cf = frame % 90u;
					float turnU = 0.0f;
					if (cf >= 28u && cf < 44u) {
						turnU = smoothstep01(28.0f, 44.0f, static_cast<float>(cf));
					} else if (cf >= 44u) {
						turnU = 1.0f;
					}
					yaw = (static_cast<float>(cycle) + turnU) * kPi;
				}
				const float speed = isSprint ? 420.0f : (isRun ? 340.0f : 160.0f);
				if (frame == 0) {
					rootWorld = MakeYawTransform(0.0f);
				} else {
					const float dirY = std::cos(yaw);
					const float dirX = -std::sin(yaw);
					rootWorld.translate.x += dirX * speed * dt;
					rootWorld.translate.y += dirY * speed * dt;
					rootWorld = MakeYawTransform(yaw, rootWorld.translate);
				}
				out.rootWorld = rootWorld;
				out.rootYawRad = yaw;
				out.phaseLabel = isSprint ? "SPRINT SPIN180" : (isRun ? "RUN" : "WALK");
				return;
			}

			if (scenario == "sit") {
				const float k = smoothstep01(0.0f, 25.0f, static_cast<float>(frame));
				applyLimbPose(
					80.0f * k, 80.0f * k,
					-80.0f * k, -80.0f * k,
					22.0f * k, 22.0f * k,
					35.0f * k, 35.0f * k,
					-4.0f * k,
					{ 0.0f, 0.0f, -26.0f * k });

				const float pelvisZ = curActorLocal.contains("npc pelvis [pelv]") ? curActorLocal["npc pelvis [pelv]"].translate.z : (68.0f - 26.0f * k);
				out.rootWorld = Nif::Transform{};
				out.sittingOrSneaking = true;
				out.hasAutoSeatPlane = true;
				out.autoSeatPlaneZ = pelvisZ - 11.0f;
				out.phaseLabel = "SIT";
				return;
			}

			if (scenario == "crouch") {
				const float k = smoothstep01(0.0f, 20.0f, static_cast<float>(frame));
				applyLimbPose(
					45.0f * k, 45.0f * k,
					-65.0f * k, -65.0f * k,
					20.0f * k, 20.0f * k,
					45.0f * k, 45.0f * k,
					20.0f * k,
					{ 0.0f, 0.0f, -18.0f * k });
				out.rootWorld = Nif::Transform{};
				out.sittingOrSneaking = true;
				out.phaseLabel = "CROUCH";
				return;
			}

			if (scenario == "showcase") {
				if (frame == 0) {
					stridePhase = 0.0f;
					rootWorld = MakeYawTransform(0.0f);
				}

				if (frame <= 44) {
					// 0..44: WIND GUST (idle + breathing + rotating/gusting crosswind 340 u/s, gust 0.55)
					out.phaseLabel = "WIND GUST";
					const float breathDeg = 1.5f * std::sin(2.0f * kPi * 0.4f * t);
					const float swayX = 0.6f * std::sin(2.0f * kPi * 0.3f * t);
					applyLimbPose(0, 0, 0, 0, 2.0f, 2.0f, 8.0f, 8.0f, breathDeg, { swayX, 0.0f, 0.0f });
					const float ang = t * 1.4f;
					out.windWorld = { std::cos(ang) * 340.0f, std::sin(ang) * 340.0f, 0.0f };
					out.windGust = 0.55f;
					out.rootWorld = rootWorld;
					return;
				}

				if (frame <= 94) {
					// 45..94: WALK -> RUN smooth ramp
					out.phaseLabel = "WALK -> RUN";
					const float u = std::clamp(static_cast<float>(frame - 45) / 49.0f, 0.0f, 1.0f);
					const float ampIn = smoothstep01(45.0f, 52.0f, static_cast<float>(frame));
					const float freq = std::lerp(1.55f, 2.35f, u);
					stridePhase += 2.0f * kPi * freq * dt;

					const float speed = std::lerp(160.0f, 340.0f, u) * ampIn;
					const float thighAmp = std::lerp(25.0f, 36.0f, u) * ampIn;
					const float kneeAmp = std::lerp(35.0f, 55.0f, u) * ampIn;
					const float armAmp = std::lerp(18.0f, 32.0f, u) * ampIn;
					const float elbowBase = std::lerp(12.0f, 38.0f, u) * ampIn;
					const float spineLean = std::lerp(2.0f, 8.0f, u) * ampIn;
					const float bobAmp = std::lerp(1.8f, 2.6f, u) * ampIn;
					const float swayAmp = std::lerp(1.2f, 1.4f, u) * ampIn;

					const float s = std::sin(stridePhase);
					const float c = std::cos(stridePhase);
					applyLimbPose(
						thighAmp * s, -thighAmp * s,
						-0.5f * kneeAmp * (1.0f - c), -0.5f * kneeAmp * (1.0f + c),
						-armAmp * s, armAmp * s,
						elbowBase + 0.3f * armAmp * (1.0f - s), elbowBase + 0.3f * armAmp * (1.0f + s),
						spineLean,
						{ swayAmp * s, 0.0f, bobAmp * std::sin(2.0f * stridePhase) });

					rootWorld.translate.y += speed * dt;
					out.rootWorld = rootWorld;
					out.windWorld = { 45.0f, -35.0f, 0.0f };
					out.windGust = 0.15f;
					return;
				}

				if (frame <= 134) {
					// 95..134: 180 TURN + SHOUT (spin 98..102, directional blast at 108 decaying over 15 frames)
					out.phaseLabel = "180 TURN + SHOUT";
					float yaw = 0.0f;
					if (frame >= 98 && frame <= 102) {
						yaw = static_cast<float>(frame - 97) / 5.0f * kPi;
					} else if (frame > 102) {
						yaw = kPi;
					}
					const float decel = 1.0f - smoothstep01(95.0f, 107.0f, static_cast<float>(frame));
					stridePhase += 2.0f * kPi * 2.2f * dt * decel;
					const float speed = 340.0f * decel;
					const float s = std::sin(stridePhase);
					const float c = std::cos(stridePhase);
					applyLimbPose(
						32.0f * decel * s, -32.0f * decel * s,
						-0.5f * 48.0f * decel * (1.0f - c), -0.5f * 48.0f * decel * (1.0f + c),
						-28.0f * decel * s, 28.0f * decel * s,
						32.0f * decel, 32.0f * decel,
						6.0f * decel,
						{ 1.2f * decel * s, 0.0f, 2.0f * decel * std::sin(2.0f * stridePhase) });

					const float dirY = std::cos(yaw);
					const float dirX = -std::sin(yaw);
					rootWorld.translate.x += dirX * speed * dt;
					rootWorld.translate.y += dirY * speed * dt;
					rootWorld = MakeYawTransform(yaw, rootWorld.translate);
					out.rootWorld = rootWorld;

					out.windWorld = { 60.0f, -40.0f, 0.0f };
					out.windGust = 0.20f;
					if (frame >= 108 && frame < 123) {
						out.hasAutoBlast = true;
						out.autoBlastStrength = 2000.0f;
						out.autoBlastDir = { 0.0f, -1.0f, 0.25f };
						out.autoBlastAge = static_cast<int>(frame - 108);
					}
					return;
				}

				if (frame <= 179) {
					// 135..179: SIT ON BENCH
					out.phaseLabel = "SIT ON BENCH";
					const float k = smoothstep01(135.0f, 155.0f, static_cast<float>(frame));
					applyLimbPose(
						80.0f * k, 80.0f * k,
						-80.0f * k, -80.0f * k,
						22.0f * k, 22.0f * k,
						35.0f * k, 35.0f * k,
						-4.0f * k,
						{ 0.0f, 0.0f, -26.0f * k });
					const float pelvisZ = curActorLocal.contains("npc pelvis [pelv]") ? curActorLocal["npc pelvis [pelv]"].translate.z : (68.0f - 26.0f * k);
					out.rootWorld = rootWorld;
					out.sittingOrSneaking = true;
					out.hasAutoSeatPlane = true;
					out.autoSeatPlaneZ = pelvisZ - 11.0f;
					out.windWorld = { 60.0f, -40.0f, 0.0f };
					out.windGust = 0.15f;
					return;
				}

				// 180..209: STAND + SETTLE
				out.phaseLabel = "STAND + SETTLE";
				const float k = 1.0f - smoothstep01(180.0f, 195.0f, static_cast<float>(frame));
				applyLimbPose(
					80.0f * k, 80.0f * k,
					-80.0f * k, -80.0f * k,
					22.0f * k, 22.0f * k,
					35.0f * k, 35.0f * k,
					-4.0f * k,
					{ 0.0f, 0.0f, -26.0f * k });
				const float pelvisZ = curActorLocal.contains("npc pelvis [pelv]") ? curActorLocal["npc pelvis [pelv]"].translate.z : (68.0f - 26.0f * k);
				out.rootWorld = rootWorld;
				if (k > 0.25f) {
					out.sittingOrSneaking = true;
					out.hasAutoSeatPlane = true;
					out.autoSeatPlaneZ = pelvisZ - 11.0f;
				}
				const float ang = t * 0.8f;
				out.windWorld = { std::cos(ang) * 140.0f, std::sin(ang) * 140.0f, 0.0f };
				out.windGust = 0.30f;
				return;
			}

			out.rootWorld = Nif::Transform{};
			out.phaseLabel = ClothOffline::detail::ToLowerCopy(scenario);
		}
	};

	// =========================================================================
	// Subcommand: inspect
	// =========================================================================
	int RunInspect(const std::vector<std::string>& args)
	{
		std::filesystem::path nifPath, xmlPath, maskPath, skelPath, outJsonPath, outVertsPath, outUvAtlasPath, outViewsPath;
		std::string shapeFilter;
		std::string colliderRigName = "cbbe_3ba";
		float colliderScale = 1.04f;

		for (size_t i = 0; i < args.size(); ++i) {
			const auto& a = args[i];
			auto next = [&]() -> std::string { return (i + 1 < args.size()) ? args[++i] : std::string{}; };
			if (a == "--nif") nifPath = next();
			else if (a == "--xml") xmlPath = next();
			else if (a == "--mask") maskPath = next();
			else if (a == "--skeleton") skelPath = next();
			else if (a == "--collider-rig") colliderRigName = next();
			else if (a == "--collider-scale") colliderScale = std::stof(next());
			else if (a == "--shape") shapeFilter = next();
			else if (a == "--out-json") outJsonPath = next();
			else if (a == "--out-verts") outVertsPath = next();
			else if (a == "--out-uv-atlas") outUvAtlasPath = next();
			else if (a == "--out-views") outViewsPath = next();
		}

		if (nifPath.empty()) {
			std::cerr << "Error: --nif <path> is required for inspect\n";
			return 1;
		}

		Nif::NifFile nif;
		std::string err;
		if (!Nif::LoadNif(nifPath, nif, err)) {
			std::cerr << "NIF load failed: " << err << "\n";
			return 1;
		}

		ClothOffline::UvMaskTexture maskTex{};
		bool hasMask = false;
		if (!maskPath.empty()) {
			if (!LoadPngRgbaWic(maskPath, maskTex, err)) {
				std::cerr << "Mask load failed: " << err << "\n";
				return 1;
			}
			hasMask = true;
		}

		ClothOffline::ColliderRigState bindColliders{};
		bool hasBindColliders = false;
		if (!skelPath.empty()) {
			Nif::NifFile skelNif;
			if (!Nif::LoadNif(skelPath, skelNif, err)) {
				std::cerr << "Skeleton NIF load failed: " << err << "\n";
				return 1;
			}
			SkeletonPoseState pose;
			pose.Init(skelNif);
			const auto repoRoot = FindRepoRoot();
			const auto rigs = ClothOffline::LoadHumanoidRigsJson(repoRoot / "features" / "Cloth Simulation" / "ClothSimulation" / "Colliders" / "HumanoidRigs.json");
			const ClothOffline::ColliderRigDef* rigDef = nullptr;
			if (auto rit = rigs.find(ClothOffline::detail::ToLowerCopy(colliderRigName)); rit != rigs.end())
				rigDef = &rit->second;
			else if (auto crit = rigs.find("cbbe_3ba"); crit != rigs.end())
				rigDef = &crit->second;
			if (rigDef) {
				ClothOffline::EvaluateColliderRigOffline(*rigDef, pose.bindActorLocal, colliderScale, bindColliders);
				hasBindColliders = true;
			}
		}

		std::vector<std::string> smpDynBones;
		std::string resolvedXmlUsed = xmlPath.string();
		if (!xmlPath.empty()) {
			ClothOffline::SmpXmlProfile prof{};
			if (ClothOffline::LoadSmpXmlFile(xmlPath, prof))
				smpDynBones = prof.dynamicClothBones;
		} else if (!nif.rootSmpXmlPath.empty()) {
			const auto autoXml = TryResolveModRelativePath(nifPath, nif.rootSmpXmlPath);
			if (!autoXml.empty()) {
				ClothOffline::SmpXmlProfile prof{};
				if (ClothOffline::LoadSmpXmlFile(autoXml, prof)) {
					smpDynBones = prof.dynamicClothBones;
					resolvedXmlUsed = autoXml.string();
				}
			}
		}

		nlohmann::json jOut;
		jOut["nif"] = nifPath.string();
		jOut["version"] = nif.headerString;
		jOut["rootSmpXmlPath"] = nif.rootSmpXmlPath;
		jOut["shapes"] = nlohmann::json::array();

		std::vector<ClothOffline::ShapeInspectResult> inspected;
		for (const auto& s : nif.shapes) {
			if (!shapeFilter.empty() && !Nif::NifFile::EqualsIC(s.name, shapeFilter))
				continue;

			std::vector<std::string> shapeDynBones = smpDynBones;
			std::string shapeXml = !s.smpXmlPath.empty() ? s.smpXmlPath : resolvedXmlUsed;
			if (xmlPath.empty() && !s.smpXmlPath.empty() && s.smpXmlPath != nif.rootSmpXmlPath) {
				const auto autoXml = TryResolveModRelativePath(nifPath, s.smpXmlPath);
				if (!autoXml.empty()) {
					ClothOffline::SmpXmlProfile prof{};
					if (ClothOffline::LoadSmpXmlFile(autoXml, prof))
						shapeDynBones = prof.dynamicClothBones;
				}
			}

			auto res = ClothOffline::InspectShapeOffline(s, shapeDynBones, shapeXml);
			if (!res.ok) continue;

			nlohmann::json js;
			js["name"] = res.name;
			js["vertCount"] = res.vertCount;
			js["triCount"] = res.triCount;
			js["boundsMin"] = { res.boundsMin.x, res.boundsMin.y, res.boundsMin.z };
			js["boundsMax"] = { res.boundsMax.x, res.boundsMax.y, res.boundsMax.z };
			js["bones"] = res.bones;
			js["smpXmlPath"] = res.smpXmlPath;
			js["smpDynamicBoneCount"] = res.smpDynamicBoneCount;
			js["smpDynamicVertPct"] = res.smpDynamicVertPct;
			js["shells"] = nlohmann::json::array();
			for (const auto& sh : res.shells) {
				js["shells"].push_back({
					{ "id", sh.id },
					{ "triCount", sh.triCount },
					{ "area", sh.area },
					{ "zMin", sh.zMin },
					{ "zMax", sh.zMax },
					{ "outwardScore", sh.outwardScore },
					{ "uvBounds", { sh.uvMin.x, sh.uvMin.y, sh.uvMax.x, sh.uvMax.y } },
					{ "uvOverlapPct", sh.uvOverlapPct },
					{ "isLikelyLining", sh.isLikelyLining }
				});
			}

			ClothDiag::MaskLintResult maskLint{};
			if (hasMask) {
				maskLint = ClothDiag::ComputeMaskLint(res.verts, res.uvs, res.triangles, maskTex);
				js["maskLint"] = {
					{ "uvBleedVerts", maskLint.uvBleedVerts },
					{ "steepMaskEdges", maskLint.steepMaskEdges },
					{ "orphanFreeClusters", maskLint.orphanFreeClusters },
					{ "freeVerts", maskLint.freeVerts }
				};
			}

			ClothDiag::BindPosePenetrationResult bindPen{};
			if (hasBindColliders) {
				std::vector<uint8_t> freeMask(res.vertCount, 0u);
				for (uint32_t vi = 0; vi < res.vertCount; ++vi) {
					if (hasMask) {
						freeMask[vi] = (maskTex.Sample(res.uvs[vi].x, res.uvs[vi].y).x >= 0.05f) ? 1u : 0u;
					} else if (res.smpDynamicVertPct > 0.0f) {
						freeMask[vi] = (res.smpWeights[vi] >= 0.05f) ? 1u : 0u;
					} else {
						freeMask[vi] = 1u;
					}
				}
				bindPen = ClothDiag::ComputeBindPosePenetration(res.verts, freeMask, bindColliders);
				js["bindPosePenetration"] = {
					{ "verts", bindPen.verts },
					{ "maxDepth", bindPen.maxDepth },
					{ "byCapsule", ClothDiag::CapsuleHitsToJson(bindPen.byCapsule) }
				};
			}

			const auto sugs = ClothDiag::BuildInspectSuggestions(maskLint, bindPen);
			js["suggestions"] = ClothDiag::SuggestionsToJson(sugs);

			jOut["shapes"].push_back(js);
			std::cout << "Shape '" << res.name << "': verts=" << res.vertCount
			          << ", tris=" << res.triCount
			          << ", bones=" << res.bones.size()
			          << " (smpDyn=" << res.smpDynamicBoneCount << ", " << std::fixed << std::setprecision(1) << res.smpDynamicVertPct << "% verts)"
			          << ", shells=" << res.shells.size() << "\n";
			for (const auto& sh : res.shells) {
				std::cout << "  shell[" << sh.id << "]: tris=" << sh.triCount
				          << ", area=" << std::setprecision(1) << sh.area
				          << ", z=[" << sh.zMin << "," << sh.zMax << "]"
				          << ", outward=" << std::setprecision(2) << sh.outwardScore
				          << ", uvOverlap=" << std::setprecision(1) << sh.uvOverlapPct << "%"
				          << (sh.isLikelyLining ? " [LINING]" : "") << "\n";
			}
			if (maskLint.evaluated || bindPen.evaluated) {
				std::cout << "  lint:";
				if (maskLint.evaluated) {
					std::cout << " free=" << maskLint.freeVerts
					          << ", uvBleed=" << maskLint.uvBleedVerts
					          << ", steepEdges=" << maskLint.steepMaskEdges
					          << ", orphanClusters=" << maskLint.orphanFreeClusters;
				}
				if (bindPen.evaluated) {
					std::cout << (maskLint.evaluated ? " |" : "")
					          << " bindPen=" << bindPen.verts << " (max " << std::setprecision(2) << bindPen.maxDepth << "u"
					          << (bindPen.byCapsule.empty() ? "" : (", top=" + bindPen.byCapsule.front().label)) << ")";
				}
				std::cout << "\n";
			}
			if (!sugs.empty()) {
				std::cout << "  suggestions:";
				for (const auto& sg : sugs)
					std::cout << " [" << sg.severity << ":" << sg.code << "@" << sg.zone << "]";
				std::cout << "\n";
			}
			inspected.push_back(std::move(res));
		}

		if (inspected.empty()) {
			std::cerr << "No matching valid shapes found in NIF\n";
			return 1;
		}

		if (!outJsonPath.empty()) {
			std::error_code ec;
			if (outJsonPath.has_parent_path()) std::filesystem::create_directories(outJsonPath.parent_path(), ec);
			std::ofstream out(outJsonPath);
			out << jOut.dump(2);
		}

		const auto& primary = inspected.front();
		if (!outVertsPath.empty()) {
			std::error_code ec;
			if (outVertsPath.has_parent_path()) std::filesystem::create_directories(outVertsPath.parent_path(), ec);
			std::ofstream csv(outVertsPath);
			csv << "vi,x,y,z,nx,ny,nz,u,v,shellId,smpWeight,zNorm,radDist\n";
			double sx = 0, sy = 0;
			for (const auto& rv : primary.verts) { sx += rv.PosBind.x; sy += rv.PosBind.y; }
			const float cx = static_cast<float>(sx / std::max<size_t>(1, primary.verts.size()));
			const float cy = static_cast<float>(sy / std::max<size_t>(1, primary.verts.size()));
			const float zSpan = std::max(primary.boundsMax.z - primary.boundsMin.z, 1e-4f);
			for (uint32_t vi = 0; vi < primary.vertCount; ++vi) {
				const auto& rv = primary.verts[vi];
				const float zNorm = (rv.PosBind.z - primary.boundsMin.z) / zSpan;
				const float rad = std::hypot(rv.PosBind.x - cx, rv.PosBind.y - cy);
				csv << vi << "," << rv.PosBind.x << "," << rv.PosBind.y << "," << rv.PosBind.z << ","
				    << rv.NormalBind.x << "," << rv.NormalBind.y << "," << rv.NormalBind.z << ","
				    << primary.uvs[vi].x << "," << primary.uvs[vi].y << ","
				    << primary.vertShellIds[vi] << "," << primary.smpWeights[vi] << ","
				    << zNorm << "," << rad << "\n";
			}
		}

		if (!outUvAtlasPath.empty()) {
			constexpr int S = 1024;
			Canvas c(S, S, 16, 18, 22);
			const float zSpan = std::max(primary.boundsMax.z - primary.boundsMin.z, 1e-4f);
			auto wrap01 = [](float v) { float r = v - std::floor(v); return r < 0.0f ? r + 1.0f : r; };
			for (uint32_t t = 0; t < primary.triCount; ++t) {
				const uint32_t i0 = primary.triangles[t * 3 + 0];
				const uint32_t i1 = primary.triangles[t * 3 + 1];
				const uint32_t i2 = primary.triangles[t * 3 + 2];
				const float u0 = wrap01(primary.uvs[i0].x), v0 = wrap01(primary.uvs[i0].y);
				const float u1 = wrap01(primary.uvs[i1].x), v1 = wrap01(primary.uvs[i1].y);
				const float u2 = wrap01(primary.uvs[i2].x), v2 = wrap01(primary.uvs[i2].y);
				if (std::max({ std::abs(u0 - u1), std::abs(u1 - u2), std::abs(u2 - u0) }) > 0.45f ||
					std::max({ std::abs(v0 - v1), std::abs(v1 - v2), std::abs(v2 - v0) }) > 0.45f)
					continue;
				const Nif::float3 base = ShellPaletteColor(primary.triShellIds[t]);
				auto colFor = [&](uint32_t vi) -> Nif::float3 {
					const float zn = std::clamp((primary.verts[vi].PosBind.z - primary.boundsMin.z) / zSpan, 0.0f, 1.0f);
					const float mod = 0.45f + 0.55f * zn;
					return { base.x * mod, base.y * mod, base.z * mod };
				};
				const int x0 = static_cast<int>(u0 * (S - 1)), y0 = static_cast<int>(v0 * (S - 1));
				const int x1 = static_cast<int>(u1 * (S - 1)), y1 = static_cast<int>(v1 * (S - 1));
				const int x2 = static_cast<int>(u2 * (S - 1)), y2 = static_cast<int>(v2 * (S - 1));
				c.DrawTri2D(x0, y0, 0.0f, x1, y1, 0.0f, x2, y2, 0.0f, colFor(i0), colFor(i1), colFor(i2), 0, 0, S, S);
			}
			// Reset zbuf so wireframe lines draw cleanly on top
			std::fill(c.zbuf.begin(), c.zbuf.end(), 1e30f);
			for (uint32_t t = 0; t < primary.triCount; ++t) {
				const uint32_t i0 = primary.triangles[t * 3 + 0];
				const uint32_t i1 = primary.triangles[t * 3 + 1];
				const uint32_t i2 = primary.triangles[t * 3 + 2];
				const float u0 = wrap01(primary.uvs[i0].x), v0 = wrap01(primary.uvs[i0].y);
				const float u1 = wrap01(primary.uvs[i1].x), v1 = wrap01(primary.uvs[i1].y);
				const float u2 = wrap01(primary.uvs[i2].x), v2 = wrap01(primary.uvs[i2].y);
				if (std::max({ std::abs(u0 - u1), std::abs(u1 - u2), std::abs(u2 - u0) }) > 0.45f ||
					std::max({ std::abs(v0 - v1), std::abs(v1 - v2), std::abs(v2 - v0) }) > 0.45f)
					continue;
				const int x0 = static_cast<int>(u0 * (S - 1)), y0 = static_cast<int>(v0 * (S - 1));
				const int x1 = static_cast<int>(u1 * (S - 1)), y1 = static_cast<int>(v1 * (S - 1));
				const int x2 = static_cast<int>(u2 * (S - 1)), y2 = static_cast<int>(v2 * (S - 1));
				c.DrawLine(x0, y0, x1, y1, 255, 255, 255);
				c.DrawLine(x1, y1, x2, y2, 255, 255, 255);
				c.DrawLine(x2, y2, x0, y0, 255, 255, 255);
			}
			SavePngRgbaWic(outUvAtlasPath, S, S, c.rgba, err);
		}

		if (!outViewsPath.empty()) {
			Canvas c(1536, 512, 18, 20, 26);
			std::vector<Nif::float3> pos(primary.vertCount), norm(primary.vertCount), colShell(primary.vertCount), colHeat(primary.vertCount), colSplit(primary.vertCount);
			const float midX = 0.5f * (primary.boundsMin.x + primary.boundsMax.x);
			for (uint32_t vi = 0; vi < primary.vertCount; ++vi) {
				pos[vi] = { primary.verts[vi].PosBind.x, primary.verts[vi].PosBind.y, primary.verts[vi].PosBind.z };
				norm[vi] = { primary.verts[vi].NormalBind.x, primary.verts[vi].NormalBind.y, primary.verts[vi].NormalBind.z };
				colShell[vi] = ShellPaletteColor(primary.vertShellIds[vi]);
				colHeat[vi] = HeatmapColor(primary.smpWeights[vi]);
				colSplit[vi] = (pos[vi].x < midX) ? colShell[vi] : colHeat[vi];
			}
			RenderMeshPanel(c, 0, 0, 512, 512, ViewDir::Front, pos, norm, colSplit, primary.triangles, primary.boundsMin, primary.boundsMax);
			RenderMeshPanel(c, 512, 0, 512, 512, ViewDir::Side, pos, norm, colSplit, primary.triangles, primary.boundsMin, primary.boundsMax);
			RenderMeshPanel(c, 1024, 0, 512, 512, ViewDir::Back, pos, norm, colSplit, primary.triangles, primary.boundsMin, primary.boundsMax);
			SavePngRgbaWic(outViewsPath, 1536, 512, c.rgba, err);
		}

		return 0;
	}

	// =========================================================================
	// Subcommand: simulate helpers & entry
	// =========================================================================
	std::vector<std::string> SplitComma(std::string_view s)
	{
		std::vector<std::string> out;
		size_t p = 0;
		while (p < s.size()) {
			size_t c = s.find(',', p);
			if (c == std::string_view::npos) c = s.size();
			std::string tok(s.substr(p, c - p));
			while (!tok.empty() && tok.front() == ' ') tok.erase(tok.begin());
			while (!tok.empty() && tok.back() == ' ') tok.pop_back();
			if (!tok.empty()) out.push_back(std::move(tok));
			p = c + 1;
		}
		return out;
	}

	Nif::float3 SkinPointWithBones(
		const ClothOffline::RenderRestVertexGPU& rv,
		const Nif::float3& p,
		const std::vector<Nif::float4>& boneMatrices,
		uint32_t boneCount)
	{
		const float w[4] = { rv.BoneWeights.x, rv.BoneWeights.y, rv.BoneWeights.z, rv.BoneWeights.w };
		Nif::float3 res{ 0, 0, 0 };
		for (int k = 0; k < 4; ++k) {
			if (w[k] <= 0.0f) continue;
			const uint32_t bi = std::min(rv.BoneIndices[k], boneCount - 1u);
			const auto& r0 = boneMatrices[bi * 3 + 0];
			const auto& r1 = boneMatrices[bi * 3 + 1];
			const auto& r2 = boneMatrices[bi * 3 + 2];
			res.x += w[k] * (r0.x * p.x + r0.y * p.y + r0.z * p.z + r0.w);
			res.y += w[k] * (r1.x * p.x + r1.y * p.y + r1.z * p.z + r1.w);
			res.z += w[k] * (r2.x * p.x + r2.y * p.y + r2.z * p.z + r2.w);
		}
		return res;
	}

	Nif::float3 SkinDirWithBones(
		const ClothOffline::RenderRestVertexGPU& rv,
		const Nif::float3& d,
		const std::vector<Nif::float4>& boneMatrices,
		uint32_t boneCount)
	{
		const float w[4] = { rv.BoneWeights.x, rv.BoneWeights.y, rv.BoneWeights.z, rv.BoneWeights.w };
		Nif::float3 res{ 0, 0, 0 };
		for (int k = 0; k < 4; ++k) {
			if (w[k] <= 0.0f) continue;
			const uint32_t bi = std::min(rv.BoneIndices[k], boneCount - 1u);
			const auto& r0 = boneMatrices[bi * 3 + 0];
			const auto& r1 = boneMatrices[bi * 3 + 1];
			const auto& r2 = boneMatrices[bi * 3 + 2];
			res.x += w[k] * (r0.x * d.x + r0.y * d.y + r0.z * d.z);
			res.y += w[k] * (r1.x * d.x + r1.y * d.y + r1.z * d.z);
			res.z += w[k] * (r2.x * d.x + r2.y * d.y + r2.z * d.z);
		}
		return ClothOffline::detail::SafeNormalize(res, d);
	}

	void EvaluateSkinnedExtraMesh(
		SkinnedExtraMesh& mesh,
		const SkeletonPoseState& pose,
		const Nif::Transform& pelvisDelta)
	{
		const uint32_t bCount = std::max<uint32_t>(static_cast<uint32_t>(mesh.shape->bones.size()), 1u);
		std::vector<Nif::float4> boneMats(static_cast<size_t>(bCount) * 3u);
		for (size_t b = 0; b < mesh.shape->bones.size(); ++b) {
			const auto& lname = mesh.boneLowerNames[b];
			Nif::Transform animLocal = mesh.boneInvS2B[b];
			auto cit = pose.curActorLocal.find(lname);
			auto bit = pose.bindActorLocal.find(lname);
			if (cit != pose.curActorLocal.end() && bit != pose.bindActorLocal.end()) {
				const Nif::Transform deltaFromBind = cit->second * bit->second.Invert();
				animLocal = deltaFromBind * mesh.boneInvS2B[b];
			} else {
				animLocal = pelvisDelta * mesh.boneInvS2B[b];
			}
			const Nif::Transform boneMat = animLocal * mesh.shape->bones[b].skinToBone;
			PackTransform3x4(boneMat, &boneMats[b * 3u]);
		}
		if (mesh.shape->bones.empty()) {
			PackTransform3x4(pelvisDelta, &boneMats[0]);
		}

		const size_t vc = mesh.verts.size();
		for (size_t vi = 0; vi < vc; ++vi) {
			const auto& rv = mesh.verts[vi];
			mesh.curPos[vi] = SkinPointWithBones(rv, { rv.PosBind.x, rv.PosBind.y, rv.PosBind.z }, boneMats, bCount);
			mesh.curNorm[vi] = SkinDirWithBones(rv, { rv.NormalBind.x, rv.NormalBind.y, rv.NormalBind.z }, boneMats, bCount);
		}
	}

	void DecodeClothOutput(
		const ClothOffline::CookedOfflineResult& cooked,
		const std::vector<ClothOffline::OutputVertexGPU>& output,
		const std::vector<Nif::float4>& boneMatrices,
		uint32_t boneCount,
		std::vector<Nif::float3>& outPos,
		std::vector<Nif::float3>& outTargetPos,
		std::vector<Nif::float3>& outNorm,
		std::vector<uint8_t>& outIsFree,
		uint32_t& outNanCount)
	{
		outPos.resize(cooked.renderVertexCount);
		outTargetPos.resize(cooked.renderVertexCount);
		outNorm.resize(cooked.renderVertexCount);
		outIsFree.assign(cooked.renderVertexCount, 0u);
		outNanCount = 0;

		for (uint32_t vi = 0; vi < cooked.renderVertexCount; ++vi) {
			const auto& rv = cooked.renderVerts[vi];
			const auto& ov = output[vi];
			const Nif::float3 targetP = SkinPointWithBones(rv, { rv.PosBind.x, rv.PosBind.y, rv.PosBind.z }, boneMatrices, boneCount);
			outTargetPos[vi] = targetP;
			if (ov.PosLocal.w > 0.0001f && std::isfinite(ov.PosLocal.x) && std::isfinite(ov.PosLocal.y) && std::isfinite(ov.PosLocal.z)) {
				outPos[vi] = { ov.PosLocal.x, ov.PosLocal.y, ov.PosLocal.z };
				const bool normOk = std::isfinite(ov.NormalLocal.x) && std::isfinite(ov.NormalLocal.y) && std::isfinite(ov.NormalLocal.z);
				outNorm[vi] = normOk
					? Nif::float3{ ov.NormalLocal.x, ov.NormalLocal.y, ov.NormalLocal.z }
					: Nif::float3{ rv.NormalBind.x, rv.NormalBind.y, rv.NormalBind.z };
				outIsFree[vi] = 1u;
			} else {
				if (!std::isfinite(ov.PosLocal.x) || !std::isfinite(ov.PosLocal.y) || !std::isfinite(ov.PosLocal.z))
					++outNanCount;
				outPos[vi] = targetP;
				outNorm[vi] = SkinDirWithBones(rv, { rv.NormalBind.x, rv.NormalBind.y, rv.NormalBind.z }, boneMatrices, boneCount);
			}
		}
	}

	std::vector<PanelKind> ParsePanelViews(const std::string& csv)
	{
		std::vector<PanelKind> out;
		for (const auto& tok : SplitComma(csv)) {
			const std::string l = ClothOffline::detail::ToLowerCopy(tok);
			if (l == "front") out.push_back(PanelKind::Front);
			else if (l == "quarter" || l == "3/4" || l == "34") out.push_back(PanelKind::Quarter);
			else if (l == "side") out.push_back(PanelKind::Side);
			else if (l == "back") out.push_back(PanelKind::Back);
			else if (l == "heatmap") out.push_back(PanelKind::Heatmap);
			else if (l == "crumple") out.push_back(PanelKind::Crumple);
		}
		if (out.empty()) {
			out = { PanelKind::Front, PanelKind::Side, PanelKind::Back, PanelKind::Heatmap };
		}
		return out;
	}

	void RenderCompositeFrame(
		Canvas& canvas,
		const std::vector<PanelKind>& views,
		uint32_t panelSize,
		const std::vector<Nif::float3>& clothPos,
		const std::vector<Nif::float3>& clothNorm,
		const std::vector<Nif::float3>& clothBaseColor,
		const std::vector<Nif::float3>& clothHeatColor,
		const std::vector<Nif::float3>* clothCrumpleColor,
		const std::vector<uint32_t>& clothTris,
		const std::vector<SkinnedExtraMesh>& extraMeshes,
		const Nif::float3& bMin,
		const Nif::float3& bMax,
		const ClothOffline::ColliderRigState* colliders,
		const OverlayPlaneMarkers& planes,
		std::string_view phaseLabel,
		uint32_t frame,
		uint32_t totalFrames,
		const Nif::float3& windWorld,
		bool waterActive,
		float wetness,
		bool blastActive,
		bool benchActive,
		bool wallActive)
	{
		std::vector<RenderMeshItem> baseItems;
		baseItems.reserve(extraMeshes.size() + 1u);
		for (const auto& em : extraMeshes) {
			baseItems.push_back({ &em.curPos, &em.curNorm, &em.curColor, &em.triangles });
		}
		baseItems.push_back({ &clothPos, &clothNorm, &clothBaseColor, &clothTris });

		std::vector<RenderMeshItem> heatItems = baseItems;
		heatItems.back().vertColor = &clothHeatColor;

		std::vector<RenderMeshItem> crumpleItems = baseItems;
		crumpleItems.back().vertColor = clothCrumpleColor ? clothCrumpleColor : &clothHeatColor;

		const int ps = static_cast<int>(panelSize);
		const int py = kHudBarHeight;
		const int ph = std::max(ps - kHudBarHeight, 32);

		for (size_t pi = 0; pi < views.size(); ++pi) {
			const int px = static_cast<int>(pi) * ps;
			const PanelKind pk = views[pi];
			ViewDir vd = ViewDir::Front;
			if (pk == PanelKind::Quarter) vd = ViewDir::Quarter;
			else if (pk == PanelKind::Side) vd = ViewDir::Side;
			else if (pk == PanelKind::Back) vd = ViewDir::Back;
			const auto& items = (pk == PanelKind::Heatmap) ? heatItems :
			                    (pk == PanelKind::Crumple ? crumpleItems : baseItems);
			RenderScenePanel(canvas, px, py, ps, ph, vd, items, bMin, bMax, colliders, &planes);
		}

		DrawHudBar(canvas, phaseLabel, frame, totalFrames, windWorld, waterActive, wetness, blastActive, benchActive, wallActive);
	}

	void StampTextOnRgba(
		std::vector<uint8_t>& rgba,
		uint32_t width, uint32_t height,
		int x, int y,
		std::string_view text,
		int scale,
		uint8_t r, uint8_t g, uint8_t b)
	{
		const int adv = 6 * scale;
		int curX = x;
		for (char ch : text) {
			if (ch != ' ') {
				const auto gbits = GetGlyph5x7(ch);
				for (int row = 0; row < 7; ++row) {
					for (int col = 0; col < 5; ++col) {
						if (gbits[row] & (1u << (4 - col))) {
							for (int sy = 0; sy < scale; ++sy) {
								for (int sx = 0; sx < scale; ++sx) {
									const int px = curX + col * scale + sx;
									const int py = y + row * scale + sy;
									if (px >= 0 && py >= 0 && px < static_cast<int>(width) && py < static_cast<int>(height)) {
										const size_t idx = (static_cast<size_t>(py) * width + static_cast<size_t>(px)) * 4u;
										rgba[idx + 0] = r;
										rgba[idx + 1] = g;
										rgba[idx + 2] = b;
										rgba[idx + 3] = 255;
									}
								}
							}
						}
					}
				}
			}
			curX += adv;
		}
	}

	int RunSimulate(const std::vector<std::string>& args)
	{
		std::filesystem::path nifPath, bodyNifPath, skelPath, xmlPath, maskPath, metricsPath, renderPath, dumpRawPath, dumpFramesDir;
		std::filesystem::path outDiagUvPath, outDiagUvPreviewPath;
		std::string shapeName, bodyShapeName;
		std::vector<std::string> rigidShapeNames;
		std::string pinModeStr = "smp";
		std::string layerModeStr = "auto";
		std::string materialArg = "wool_cape";
		std::string colliderRigName = "cbbe_3ba";
		std::string colorModeStr = "shell";
		std::string viewsStr;
		std::string windDirStr = "rotating";
		std::vector<std::string> pinBones;
		std::vector<std::string> scenarios = { "idle" };
		uint32_t substeps = 6;
		uint32_t frames = 120;
		bool framesExplicit = false;
		uint32_t frameStride = 3;
		uint32_t panelSize = 384;
		int proxyTargetArg = 640;
		bool showColliders = true;
		float petticoatOverride = -1.0f;
		float petticoatFullOverride = -1.0f;
		float colliderScale = 1.04f;
		float margin = 1.0f;
		float seamFade = 6.0f;
		bool substeppedInertia = true;
		bool antiTunnel = false;
		bool trapUnwind = false;

		float windSpeedOverride = -1.0f;
		float windGustOverride = 0.45f;
		bool windGustExplicit = false;
		float waterZ = -1e5f;
		float wetnessVal = 0.0f;
		int blastFrame = -1;
		float blastStrength = 1800.0f;
		Nif::float3 blastDir{ 0.0f, -1.0f, 0.2f };
		float seatZ = -1e5f;
		float wallY = -1e5f;
		std::string selfColModeStr = "off";
		float selfColThickness = 0.75f;
		float selfColFriction = 0.20f;
		float selfColStiffness = 0.50f;
		uint32_t selfColStride = 0u;  // 0 = auto (1 for point, 2 for triangle)
		float selfColSeamFade = 4.0f;
		std::filesystem::path selfColMaskPath;

		for (size_t i = 0; i < args.size(); ++i) {
			const auto& a = args[i];
			auto next = [&]() -> std::string { return (i + 1 < args.size()) ? args[++i] : std::string{}; };
			if (a == "--nif") nifPath = next();
			else if (a == "--body-nif") bodyNifPath = next();
			else if (a == "--body-shape") bodyShapeName = next();
			else if (a == "--rigid-shapes") rigidShapeNames = SplitComma(next());
			else if (a == "--shape") shapeName = next();
			else if (a == "--skeleton") skelPath = next();
			else if (a == "--xml") xmlPath = next();
			else if (a == "--mask") maskPath = next();
			else if (a == "--pin-mode") pinModeStr = next();
			else if (a == "--pin-bones") pinBones = SplitComma(next());
			else if (a == "--layer-mode") layerModeStr = next();
			else if (a == "--material") materialArg = next();
			else if (a == "--petticoat") petticoatOverride = std::stof(next());
			else if (a == "--petticoat-fullness") petticoatFullOverride = std::stof(next());
			else if (a == "--substeps") substeps = std::clamp<uint32_t>(std::stoul(next()), 1u, 12u);
			else if (a == "--scenario") scenarios = SplitComma(next());
			else if (a == "--frames") { frames = std::max<uint32_t>(std::stoul(next()), 1u); framesExplicit = true; }
			else if (a == "--collider-rig") colliderRigName = next();
			else if (a == "--collider-scale") colliderScale = std::stof(next());
			else if (a == "--margin") margin = std::stof(next());
			else if (a == "--seam-fade") seamFade = std::stof(next());
			else if (a == "--substepped-inertia") substeppedInertia = (std::stoi(next()) != 0);
			else if (a == "--anti-tunnel") antiTunnel = (std::stoi(next()) != 0);
			else if (a == "--trap-unwind") trapUnwind = (std::stoi(next()) != 0);
			else if (a == "--show-colliders") showColliders = (std::stoi(next()) != 0);
			else if (a == "--color-mode") colorModeStr = next();
			else if (a == "--wind-speed") windSpeedOverride = std::stof(next());
			else if (a == "--wind-dir") windDirStr = next();
			else if (a == "--wind-gust") { windGustOverride = std::clamp(std::stof(next()), 0.0f, 1.0f); windGustExplicit = true; }
			else if (a == "--water-z") waterZ = std::stof(next());
			else if (a == "--wetness") wetnessVal = std::clamp(std::stof(next()), 0.0f, 1.0f);
			else if (a == "--blast-frame") blastFrame = std::stoi(next());
			else if (a == "--blast-strength") blastStrength = std::stof(next());
			else if (a == "--blast-dir") {
				const auto toks = SplitComma(next());
				if (toks.size() >= 3) {
					blastDir = { std::stof(toks[0]), std::stof(toks[1]), std::stof(toks[2]) };
				}
			}
			else if (a == "--seat-z") seatZ = std::stof(next());
			else if (a == "--wall-y") wallY = std::stof(next());
			else if (a == "--dump-raw") dumpRawPath = next();
			else if (a == "--dump-frames-dir") dumpFramesDir = next();
			else if (a == "--frame-stride") frameStride = std::max<uint32_t>(std::stoul(next()), 1u);
			else if (a == "--panel-size") panelSize = std::clamp<uint32_t>(std::stoul(next()), 128u, 2048u);
			else if (a == "--proxy-target") proxyTargetArg = std::stoi(next());
			else if (a == "--views") viewsStr = next();
			else if (a == "--metrics") metricsPath = next();
			else if (a == "--render") renderPath = next();
			else if (a == "--out-diag-uv") outDiagUvPath = next();
			else if (a == "--out-diag-uv-preview") outDiagUvPreviewPath = next();
			else if (a == "--self-col-mode") selfColModeStr = next();
			else if (a == "--self-col-thickness") selfColThickness = std::max(0.0f, std::stof(next()));
			else if (a == "--self-col-friction") selfColFriction = std::clamp(std::stof(next()), 0.0f, 1.0f);
			else if (a == "--self-col-stiffness") selfColStiffness = std::clamp(std::stof(next()), 0.0f, 1.0f);
			else if (a == "--self-col-stride") selfColStride = std::clamp<uint32_t>(std::stoul(next()), 0u, 12u);
			else if (a == "--self-col-mask") selfColMaskPath = next();
			else if (a == "--self-col-seam-fade") selfColSeamFade = std::max(0.0f, std::stof(next()));
		}

		if (nifPath.empty() || shapeName.empty() || skelPath.empty()) {
			std::cerr << "Error: --nif, --shape, and --skeleton are required for simulate\n";
			return 1;
		}

		if (!framesExplicit) {
			for (const auto& sc : scenarios) {
				if (sc == "showcase") { frames = 210; break; }
			}
		}

		const ColorMode colorMode = (ClothOffline::detail::ToLowerCopy(colorModeStr) == "outfit") ? ColorMode::Outfit : ColorMode::Shell;
		const std::vector<PanelKind> panelViews = ParsePanelViews(viewsStr);
		const bool windDirRotating = (ClothOffline::detail::ToLowerCopy(windDirStr) == "rotating");
		float windDirDeg = 0.0f;
		if (!windDirRotating) {
			try { windDirDeg = std::stof(windDirStr); } catch (...) { windDirDeg = 0.0f; }
		}

		const auto repoRoot = FindRepoRoot();
		const auto featureDir = repoRoot / "features" / "Cloth Simulation";
		const auto shadersDir = featureDir / "Shaders";
		const auto materials = ClothOffline::LoadMaterialsJson(featureDir / "ClothSimulation" / "Materials" / "DefaultMaterials.json");
		const auto rigs = ClothOffline::LoadHumanoidRigsJson(featureDir / "ClothSimulation" / "Colliders" / "HumanoidRigs.json");

		Nif::NifFile nif, bodyNif, skelNif;
		std::string err;
		if (!Nif::LoadNif(nifPath, nif, err)) { std::cerr << "NIF error: " << err << "\n"; return 1; }
		if (!Nif::LoadNif(skelPath, skelNif, err)) { std::cerr << "Skeleton NIF error: " << err << "\n"; return 1; }
		if (!bodyNifPath.empty()) {
			if (!Nif::LoadNif(bodyNifPath, bodyNif, err)) { std::cerr << "Body NIF error: " << err << "\n"; return 1; }
		}

		const Nif::ShapeData* shape = nif.FindShapeByName(shapeName);
		if (!shape) { std::cerr << "Shape '" << shapeName << "' not found in " << nifPath.string() << "\n"; return 1; }

		std::vector<SkinnedExtraMesh> extraMeshes;
		if (!bodyShapeName.empty()) {
			const Nif::NifFile& bSrc = bodyNifPath.empty() ? nif : bodyNif;
			const Nif::ShapeData* bShape = bSrc.FindShapeByName(bodyShapeName);
			if (!bShape) {
				std::cerr << "Body shape '" << bodyShapeName << "' not found\n";
				return 1;
			}
			SkinnedExtraMesh bm;
			if (!BuildSkinnedExtraMesh(*bShape, { 0.86f, 0.74f, 0.66f }, bm, err)) {
				std::cerr << "Body shape decode failed: " << err << "\n";
				return 1;
			}
			extraMeshes.push_back(std::move(bm));
		}
		for (const auto& rName : rigidShapeNames) {
			const Nif::ShapeData* rShape = nif.FindShapeByName(rName);
			if (!rShape) {
				std::cerr << "Warning: rigid shape '" << rName << "' not found in " << nifPath.string() << "\n";
				continue;
			}
			SkinnedExtraMesh rm;
			if (!BuildSkinnedExtraMesh(*rShape, { 0.17f, 0.20f, 0.28f }, rm, err)) {
				std::cerr << "Warning: rigid shape '" << rName << "' decode failed: " << err << "\n";
				continue;
			}
			extraMeshes.push_back(std::move(rm));
		}

		ClothOffline::CookConfig cookCfg{};
		cookCfg.pinMode = ClothOffline::ParsePinMode(pinModeStr);
		cookCfg.layerCouplingMode = ClothOffline::ParseLayerCouplingMode(layerModeStr);
		cookCfg.pinBones = pinBones;
		if (proxyTargetArg <= 0) {
			cookCfg.enableProxyMesh = false;
		} else {
			cookCfg.enableProxyMesh = true;
			cookCfg.proxyTargetParticles = std::clamp<uint32_t>(static_cast<uint32_t>(proxyTargetArg), 256u, 960u);
		}

		// Load material preset or JSON override file, or SMP material if pin-mode is smp and --material wasn't explicit
		bool materialExplicit = false;
		for (const auto& a : args) { if (a == "--material") { materialExplicit = true; break; } }

		if (!xmlPath.empty()) {
			ClothOffline::SmpXmlProfile prof{};
			if (ClothOffline::LoadSmpXmlFile(xmlPath, prof)) {
				cookCfg.smpDynamicBones = prof.dynamicClothBones;
				cookCfg.freeWeightThreshold = prof.freeWeightThreshold;
				if (!materialExplicit) cookCfg.material = prof.material;
			}
		} else if (!shape->smpXmlPath.empty() || !nif.rootSmpXmlPath.empty()) {
			const std::string& rel = !shape->smpXmlPath.empty() ? shape->smpXmlPath : nif.rootSmpXmlPath;
			const auto autoXml = TryResolveModRelativePath(nifPath, rel);
			if (!autoXml.empty()) {
				ClothOffline::SmpXmlProfile prof{};
				if (ClothOffline::LoadSmpXmlFile(autoXml, prof)) {
					cookCfg.smpDynamicBones = prof.dynamicClothBones;
					cookCfg.freeWeightThreshold = prof.freeWeightThreshold;
					if (!materialExplicit) cookCfg.material = prof.material;
				}
			}
		}

		if (materialExplicit) {
			std::filesystem::path matPath(materialArg);
			if (std::filesystem::exists(matPath)) {
				try {
					std::ifstream mf(matPath);
					nlohmann::json mj = nlohmann::json::parse(mf, nullptr, true, true);
					ClothOffline::ApplyMaterialJsonFields(mj, cookCfg.material);
					cookCfg.material.name = mj.value("name", matPath.stem().string());
				} catch (...) {}
			} else {
				const std::string lk = ClothOffline::detail::ToLowerCopy(materialArg);
				if (auto mit = materials.find(lk); mit != materials.end()) cookCfg.material = mit->second;
				else if (auto wit = materials.find("wool_cape"); wit != materials.end()) cookCfg.material = wit->second;
			}
		}
		if (petticoatOverride >= 0.0f) cookCfg.material.petticoatStrength = std::clamp(petticoatOverride, 0.0f, 1.0f);
		if (petticoatFullOverride >= 0.0f) cookCfg.material.petticoatFullness = std::clamp(petticoatFullOverride, 0.5f, 1.5f);

		if (!maskPath.empty()) {
			if (!LoadPngRgbaWic(maskPath, cookCfg.maskTexture, err)) {
				std::cerr << "Mask load failed: " << err << "\n";
				return 1;
			}
			cookCfg.hasMask = true;
		}
		cookCfg.selfColSeamFade = selfColSeamFade;
		if (!selfColMaskPath.empty()) {
			if (!LoadPngRgbaWic(selfColMaskPath, cookCfg.selfColMaskTexture, err)) {
				std::cerr << "Self-collision mask load failed: " << err << "\n";
				return 1;
			}
			cookCfg.hasSelfColMask = true;
		}
		auto parseScMode = [](std::string_view s) -> uint32_t {
			const std::string l = ClothOffline::detail::ToLowerCopy(s);
			if (l == "point" || l == "pt" || l == "pointpoint" || l == "1") return 1u;
			if (l == "triangle" || l == "tri" || l == "pointtriangle" || l == "2") return 2u;
			return 0u;
		};
		auto scModeName = [](uint32_t m) -> const char* {
			if (m == 1u) return "point";
			if (m == 2u) return "triangle";
			return "off";
		};
		const uint32_t selfColMode = parseScMode(selfColModeStr);

		auto cooked = ClothOffline::CookShapeOffline(*shape, cookCfg);
		if (!cooked.ok) {
			std::cerr << "Cook failed: " << cooked.error << "\n";
			return 1;
		}

		// Precompute diagnostic topology metadata & proxy fidelity ONCE per cook
		Nif::float3 pelvisBindPos{ 0.0f, 0.0f, 70.0f };
		{
			bool foundPelvis = false;
			for (const auto& b : shape->bones) {
				if (ClothOffline::detail::ContainsIC(b.name, "pelvis")) {
					pelvisBindPos = b.skinToBone.Invert().translate;
					foundPelvis = true;
					break;
				}
			}
			if (!foundPelvis) {
				double sx = 0.0, sy = 0.0, sz = 0.0;
				uint32_t cnt = 0;
				for (uint32_t vi = 0; vi < cooked.renderVertexCount; ++vi) {
					if (cooked.renderVerts[vi].PosBind.w > 0.0f) {
						sx += cooked.renderVerts[vi].PosBind.x;
						sy += cooked.renderVerts[vi].PosBind.y;
						sz += cooked.renderVerts[vi].PosBind.z;
						++cnt;
					}
				}
				if (cnt > 0) pelvisBindPos = { static_cast<float>(sx / cnt), static_cast<float>(sy / cnt), static_cast<float>(sz / cnt) };
			}
		}
		const auto precompDiag = ClothDiag::BuildPrecomputedMeshDiag(cooked, pelvisBindPos);

		// Precompute base cloth vertex colors (shell vs outfit mode)
		std::vector<Nif::float3> clothBaseColor(cooked.renderVertexCount);
		if (colorMode == ColorMode::Outfit) {
			auto insp = ClothOffline::InspectShapeOffline(*shape, cookCfg.smpDynamicBones, "");
			for (uint32_t vi = 0; vi < cooked.renderVertexCount; ++vi) {
				const uint32_t sid = (insp.ok && vi < insp.vertShellIds.size()) ? insp.vertShellIds[vi] : 0u;
				const float zMin = (insp.ok && sid < insp.shells.size()) ? insp.shells[sid].zMin : 44.0f;
				const float zMax = (insp.ok && sid < insp.shells.size()) ? insp.shells[sid].zMax : 104.0f;
				clothBaseColor[vi] = OutfitShellColor(sid, cooked.renderVerts[vi].PosBind.z, zMin, zMax);
			}
		} else {
			for (uint32_t vi = 0; vi < cooked.renderVertexCount; ++vi) {
				const uint32_t sid = cooked.renderVertShell[vi];
				clothBaseColor[vi] = (sid < cooked.shellCount) ? ShellPaletteColor(sid) : Nif::float3{ 0.55f, 0.58f, 0.62f };
			}
		}

		// Default heat color (updated with penetration/clipping when heatmap panel is rendered)
		std::vector<Nif::float3> defaultHeatColor(cooked.renderVertexCount);
		for (uint32_t vi = 0; vi < cooked.renderVertexCount; ++vi) {
			defaultHeatColor[vi] = HeatmapColor(cooked.renderFreeWeights[vi]);
		}

		const bool needsHeatmapView = std::find(panelViews.begin(), panelViews.end(), PanelKind::Heatmap) != panelViews.end();
		const bool needsCrumpleView = std::find(panelViews.begin(), panelViews.end(), PanelKind::Crumple) != panelViews.end();

		// Setup raw RGB24 dump stream and PNG frame directory if requested
		const uint32_t dumpWidth = static_cast<uint32_t>(panelViews.size()) * panelSize;
		const uint32_t dumpHeight = panelSize;
		std::ofstream dumpRawStream;
		uint32_t dumpedFrameCount = 0;
		if (!dumpRawPath.empty()) {
			std::error_code ec;
			if (dumpRawPath.has_parent_path()) std::filesystem::create_directories(dumpRawPath.parent_path(), ec);
			dumpRawStream.open(dumpRawPath, std::ios::binary | std::ios::trunc);
			if (!dumpRawStream.is_open()) {
				std::cerr << "Failed to open --dump-raw output: " << dumpRawPath.string() << "\n";
				return 1;
			}
			const uint32_t header[3] = { dumpWidth, dumpHeight, 0u };
			dumpRawStream.write(reinterpret_cast<const char*>(header), sizeof(header));
		}
		if (!dumpFramesDir.empty()) {
			std::error_code ec;
			std::filesystem::create_directories(dumpFramesDir, ec);
		}
		const bool hasFrameDump = dumpRawStream.is_open() || !dumpFramesDir.empty();

		const ClothOffline::ColliderRigDef* rigDef = nullptr;
		if (auto rit = rigs.find(ClothOffline::detail::ToLowerCopy(colliderRigName)); rit != rigs.end())
			rigDef = &rit->second;
		else if (auto crit = rigs.find("cbbe_3ba"); crit != rigs.end())
			rigDef = &crit->second;

		// =====================================================================
		// Initialize Headless D3D11 Device & Compile Real Shaders
		// =====================================================================
		ComPtr<ID3D11Device> device;
		ComPtr<ID3D11DeviceContext> ctx;
		D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
		HRESULT hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, &fl, 1, D3D11_SDK_VERSION, &device, nullptr, &ctx);
		if (FAILED(hr)) {
			hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, &fl, 1, D3D11_SDK_VERSION, &device, nullptr, &ctx);
			if (FAILED(hr)) { std::cerr << "D3D11CreateDevice failed\n"; return 1; }
		}

		ComPtr<ID3D11ComputeShader> fusedCS, selfColTriCS, selfColApplyCS, proxyNormalsCS, finalizeCS;
		if (!CompileComputeShader(device.Get(), shadersDir / "ClothSimulation" / "ClothSimulateFusedCS.hlsl", shadersDir, fusedCS, err) ||
			!CompileComputeShader(device.Get(), shadersDir / "ClothSimulation" / "ClothSelfCollideTriCS.hlsl", shadersDir, selfColTriCS, err) ||
			!CompileComputeShader(device.Get(), shadersDir / "ClothSimulation" / "ClothSelfCollideApplyCS.hlsl", shadersDir, selfColApplyCS, err) ||
			!CompileComputeShader(device.Get(), shadersDir / "ClothSimulation" / "ClothProxyNormalsCS.hlsl", shadersDir, proxyNormalsCS, err) ||
			!CompileComputeShader(device.Get(), shadersDir / "ClothSimulation" / "ClothFinalizeCS.hlsl", shadersDir, finalizeCS, err)) {
			std::cerr << err << "\n";
			return 1;
		}

		// Create GPU buffers matching ClothTopology.cpp & ClothSimulation.cpp
		ComPtr<ID3D11Buffer> simRestBuf, renderRestBuf, activeRenderIdxBuf, stretchBuf, stretchBatchBuf, bendBuf, bendBatchBuf, triBuf, renderAdjBuf, proxyAdjBuf, signedLayerBuf, selfColDataBuf;
		ComPtr<ID3D11ShaderResourceView> simRestSrv, renderRestSrv, activeRenderIdxSrv, stretchSrv, stretchBatchSrv, bendSrv, bendBatchSrv, triSrv, renderAdjSrv, proxyAdjSrv, signedLayerSrv, selfColDataSrv;
		ComPtr<ID3D11UnorderedAccessView> dummyUav;

		CreateStructuredBuffer(device.Get(), cooked.simParticles.data(), cooked.simParticles.size(), false, false, simRestBuf, simRestSrv, dummyUav);
		CreateStructuredBuffer(device.Get(), cooked.renderVerts.data(), cooked.renderVerts.size(), false, false, renderRestBuf, renderRestSrv, dummyUav);
		if (!cooked.activeRenderIndices.empty())
			CreateStructuredBuffer(device.Get(), cooked.activeRenderIndices.data(), cooked.activeRenderIndices.size(), false, false, activeRenderIdxBuf, activeRenderIdxSrv, dummyUav);
		else {
			uint32_t z = 0;
			CreateStructuredBuffer(device.Get(), &z, 1, false, false, activeRenderIdxBuf, activeRenderIdxSrv, dummyUav);
		}
		if (!cooked.stretchConstraints.empty())
			CreateStructuredBuffer(device.Get(), cooked.stretchConstraints.data(), cooked.stretchConstraints.size(), false, false, stretchBuf, stretchSrv, dummyUav);
		else {
			ClothOffline::EdgeConstraintGPU z{};
			CreateStructuredBuffer(device.Get(), &z, 1, false, false, stretchBuf, stretchSrv, dummyUav);
		}
		if (!cooked.stretchBatches.empty())
			CreateStructuredBuffer(device.Get(), cooked.stretchBatches.data(), cooked.stretchBatches.size(), false, false, stretchBatchBuf, stretchBatchSrv, dummyUav);
		else {
			ClothOffline::ColorBatch z{};
			CreateStructuredBuffer(device.Get(), &z, 1, false, false, stretchBatchBuf, stretchBatchSrv, dummyUav);
		}
		if (!cooked.bendConstraints.empty())
			CreateStructuredBuffer(device.Get(), cooked.bendConstraints.data(), cooked.bendConstraints.size(), false, false, bendBuf, bendSrv, dummyUav);
		else {
			ClothOffline::EdgeConstraintGPU z{};
			CreateStructuredBuffer(device.Get(), &z, 1, false, false, bendBuf, bendSrv, dummyUav);
		}
		if (!cooked.bendBatches.empty())
			CreateStructuredBuffer(device.Get(), cooked.bendBatches.data(), cooked.bendBatches.size(), false, false, bendBatchBuf, bendBatchSrv, dummyUav);
		else {
			ClothOffline::ColorBatch z{};
			CreateStructuredBuffer(device.Get(), &z, 1, false, false, bendBatchBuf, bendBatchSrv, dummyUav);
		}
		CreateStructuredBuffer(device.Get(), cooked.clothTriangles.data(), cooked.clothTriangles.size(), false, false, triBuf, triSrv, dummyUav);
		CreateStructuredBuffer(device.Get(), cooked.flatRenderAdjTris.data(), cooked.flatRenderAdjTris.size(), false, false, renderAdjBuf, renderAdjSrv, dummyUav);
		CreateStructuredBuffer(device.Get(), cooked.flatProxyAdjTris.data(), cooked.flatProxyAdjTris.size(), false, false, proxyAdjBuf, proxyAdjSrv, dummyUav);
		CreateStructuredBuffer(device.Get(), cooked.signedLayerConstraints.data(), cooked.signedLayerConstraints.size(), false, false, signedLayerBuf, signedLayerSrv, dummyUav);
		if (!cooked.selfColData.empty())
			CreateStructuredBuffer(device.Get(), cooked.selfColData.data(), cooked.selfColData.size(), false, false, selfColDataBuf, selfColDataSrv, dummyUav);
		else {
			Nif::float4 z{ 0.0f, 1.5f, 0.0f, 0.0f };
			CreateStructuredBuffer(device.Get(), &z, 1, false, false, selfColDataBuf, selfColDataSrv, dummyUav);
		}

		ComPtr<ID3D11Buffer> particleBuf, selfColScratchBuf, proxyFrameBuf, outputBuf, curBonesBuf, cbBuf;
		ComPtr<ID3D11ShaderResourceView> particleSrv, selfColScratchSrv, proxyFrameSrv, outputSrv, curBonesSrv;
		ComPtr<ID3D11UnorderedAccessView> particleUav, selfColScratchUav, proxyFrameUav, outputUav;

		CreateStructuredBuffer<ClothOffline::SimParticleStateGPU>(device.Get(), nullptr, cooked.activeSimCount, true, false, particleBuf, particleSrv, particleUav);
		CreateStructuredBuffer<SelfColScratchGPU>(device.Get(), nullptr, cooked.activeSimCount, true, false, selfColScratchBuf, selfColScratchSrv, selfColScratchUav);
		CreateStructuredBuffer<ClothOffline::ProxyVertexFrameGPU>(device.Get(), nullptr, cooked.activeSimCount, true, false, proxyFrameBuf, proxyFrameSrv, proxyFrameUav);
		CreateStructuredBuffer<ClothOffline::OutputVertexGPU>(device.Get(), nullptr, cooked.renderVertexCount, true, false, outputBuf, outputSrv, outputUav);
		const uint32_t boneCount = std::max(cooked.boneCount, 1u);
		CreateStructuredBuffer<Nif::float4>(device.Get(), nullptr, static_cast<size_t>(boneCount) * 3u, false, true, curBonesBuf, curBonesSrv, dummyUav);

		{
			D3D11_BUFFER_DESC cbDesc{};
			cbDesc.ByteWidth = sizeof(ClothOffline::SimFrameCB);
			cbDesc.Usage = D3D11_USAGE_DYNAMIC;
			cbDesc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
			cbDesc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
			device->CreateBuffer(&cbDesc, nullptr, &cbBuf);
		}

		// Timestamp queries for GPU timing
		ComPtr<ID3D11Query> qDisjoint, qStart, qEnd;
		{
			D3D11_QUERY_DESC qd{};
			qd.Query = D3D11_QUERY_TIMESTAMP_DISJOINT;
			device->CreateQuery(&qd, &qDisjoint);
			qd.Query = D3D11_QUERY_TIMESTAMP;
			device->CreateQuery(&qd, &qStart);
			device->CreateQuery(&qd, &qEnd);
		}

		// Precompute per-shape bone lower names and bind transforms
		std::vector<std::string> shapeBoneLower(shape->bones.size());
		std::vector<Nif::Transform> shapeBoneInvS2B(shape->bones.size());
		for (size_t b = 0; b < shape->bones.size(); ++b) {
			shapeBoneLower[b] = ClothOffline::detail::ToLowerCopy(
				ClothOffline::detail::StripSmpAutoRenamePrefix(shape->bones[b].name));
			shapeBoneInvS2B[b] = shape->bones[b].skinToBone.Invert();
		}

		// Determine ordered (outerShell -> innerShell) pairs from rest-pose geometry for layer clipping metrics
		std::vector<ClothDiag::OuterInnerPair> outerInnerPairs;
		std::vector<uint8_t> shellIsOuterRole(cooked.shellCount, 0u);
		if (cooked.shellCount > 1) {
			const uint32_t rTriCount = static_cast<uint32_t>(cooked.renderTriangles.size() / 3u);
			// Compute rest pelvis center XY
			Nif::float3 restCenter{ 0, 0, 0 };
			{
				double sx = 0, sy = 0, sz = 0; uint32_t cnt = 0;
				for (uint32_t vi = 0; vi < cooked.renderVertexCount; ++vi) {
					if (cooked.renderFreeWeights[vi] > 0.05f) {
						sx += cooked.renderVerts[vi].PosBind.x;
						sy += cooked.renderVerts[vi].PosBind.y;
						sz += cooked.renderVerts[vi].PosBind.z;
						++cnt;
					}
				}
				if (cnt > 0) restCenter = { static_cast<float>(sx / cnt), static_cast<float>(sy / cnt), static_cast<float>(sz / cnt) };
			}
			// Spatial grid over rest triangles
			constexpr float kRestCell = 6.0f;
			std::unordered_map<ClothOffline::detail::WeldKey, std::vector<uint32_t>, ClothOffline::detail::WeldKeyHash> restGrid;
			std::vector<Nif::float3> restTriOutN(rTriCount);
			std::vector<uint32_t> restTriShell(rTriCount, ClothOffline::kInvalidSimIndex);
			for (uint32_t t = 0; t < rTriCount; ++t) {
				const uint32_t i0 = cooked.renderTriangles[t * 3 + 0];
				const uint32_t i1 = cooked.renderTriangles[t * 3 + 1];
				const uint32_t i2 = cooked.renderTriangles[t * 3 + 2];
				const uint32_t s0 = cooked.renderVertShell[i0];
				if (s0 >= cooked.shellCount) continue;
				restTriShell[t] = s0;
				const Nif::float3 p0{ cooked.renderVerts[i0].PosBind.x, cooked.renderVerts[i0].PosBind.y, cooked.renderVerts[i0].PosBind.z };
				const Nif::float3 p1{ cooked.renderVerts[i1].PosBind.x, cooked.renderVerts[i1].PosBind.y, cooked.renderVerts[i1].PosBind.z };
				const Nif::float3 p2{ cooked.renderVerts[i2].PosBind.x, cooked.renderVerts[i2].PosBind.y, cooked.renderVerts[i2].PosBind.z };
				Nif::float3 n = ClothOffline::detail::SafeNormalize(
					ClothOffline::detail::Cross3(ClothOffline::detail::Sub3(p1, p0), ClothOffline::detail::Sub3(p2, p0)), { 0, -1, 0 });
				const Nif::float3 cent = ClothOffline::detail::Scale3(ClothOffline::detail::Add3(ClothOffline::detail::Add3(p0, p1), p2), 1.0f / 3.0f);
				if (ClothOffline::detail::Dot3(n, { cent.x - restCenter.x, cent.y - restCenter.y, 0.0f }) < 0.0f)
					n = ClothOffline::detail::Scale3(n, -1.0f);
				restTriOutN[t] = n;
				const int32_t minX = static_cast<int32_t>(std::floor((std::min({ p0.x, p1.x, p2.x }) - 3.0f) / kRestCell));
				const int32_t maxX = static_cast<int32_t>(std::floor((std::max({ p0.x, p1.x, p2.x }) + 3.0f) / kRestCell));
				const int32_t minY = static_cast<int32_t>(std::floor((std::min({ p0.y, p1.y, p2.y }) - 3.0f) / kRestCell));
				const int32_t maxY = static_cast<int32_t>(std::floor((std::max({ p0.y, p1.y, p2.y }) + 3.0f) / kRestCell));
				const int32_t minZ = static_cast<int32_t>(std::floor((std::min({ p0.z, p1.z, p2.z }) - 3.0f) / kRestCell));
				const int32_t maxZ = static_cast<int32_t>(std::floor((std::max({ p0.z, p1.z, p2.z }) + 3.0f) / kRestCell));
				for (int32_t gx = minX; gx <= maxX; ++gx)
					for (int32_t gy = minY; gy <= maxY; ++gy)
						for (int32_t gz = minZ; gz <= maxZ; ++gz)
							restGrid[{ gx, gy, gz }].push_back(t);
			}

			// Measure average rest signed offset for each ordered pair (sA, sB)
			std::vector<std::vector<double>> pairSignedSum(cooked.shellCount, std::vector<double>(cooked.shellCount, 0.0));
			std::vector<std::vector<uint32_t>> pairHits(cooked.shellCount, std::vector<uint32_t>(cooked.shellCount, 0u));
			for (uint32_t vi = 0; vi < cooked.renderVertexCount; vi += 2u) {
				if (cooked.renderFreeWeights[vi] <= 0.05f) continue;
				const uint32_t sA = cooked.renderVertShell[vi];
				if (sA >= cooked.shellCount) continue;
				const Nif::float3 p{ cooked.renderVerts[vi].PosBind.x, cooked.renderVerts[vi].PosBind.y, cooked.renderVerts[vi].PosBind.z };
				const int32_t cx = static_cast<int32_t>(std::floor(p.x / kRestCell));
				const int32_t cy = static_cast<int32_t>(std::floor(p.y / kRestCell));
				const int32_t cz = static_cast<int32_t>(std::floor(p.z / kRestCell));
				std::vector<float> bestD2(cooked.shellCount, 36.0f);
				std::vector<float> bestSd(cooked.shellCount, 0.0f);
				for (int32_t dx = -1; dx <= 1; ++dx)
					for (int32_t dy = -1; dy <= 1; ++dy)
						for (int32_t dz = -1; dz <= 1; ++dz) {
							auto git = restGrid.find({ cx + dx, cy + dy, cz + dz });
							if (git == restGrid.end()) continue;
							for (uint32_t t : git->second) {
								const uint32_t sB = restTriShell[t];
								if (sB == sA || sB >= cooked.shellCount) continue;
								const uint32_t i0 = cooked.renderTriangles[t * 3 + 0];
								const uint32_t i1 = cooked.renderTriangles[t * 3 + 1];
								const uint32_t i2 = cooked.renderTriangles[t * 3 + 2];
								float u = 0, v = 0; Nif::float3 cp{};
								const float d2 = ClothOffline::detail::ClosestPointOnTriangle(
									p,
									{ cooked.renderVerts[i0].PosBind.x, cooked.renderVerts[i0].PosBind.y, cooked.renderVerts[i0].PosBind.z },
									{ cooked.renderVerts[i1].PosBind.x, cooked.renderVerts[i1].PosBind.y, cooked.renderVerts[i1].PosBind.z },
									{ cooked.renderVerts[i2].PosBind.x, cooked.renderVerts[i2].PosBind.y, cooked.renderVerts[i2].PosBind.z },
									u, v, cp);
								if (d2 < bestD2[sB]) {
									bestD2[sB] = d2;
									bestSd[sB] = ClothOffline::detail::Dot3(ClothOffline::detail::Sub3(p, cp), restTriOutN[t]);
								}
							}
						}
				for (uint32_t sB = 0; sB < cooked.shellCount; ++sB) {
					if (sB != sA && bestD2[sB] < 36.0f) {
						pairSignedSum[sA][sB] += bestSd[sB];
						pairHits[sA][sB]++;
					}
				}
			}
			for (uint32_t sA = 0; sA < cooked.shellCount; ++sA) {
				for (uint32_t sB = sA + 1; sB < cooked.shellCount; ++sB) {
					const float avgAB = pairHits[sA][sB] > 10 ? static_cast<float>(pairSignedSum[sA][sB] / pairHits[sA][sB]) : 0.0f;
					const float avgBA = pairHits[sB][sA] > 10 ? static_cast<float>(pairSignedSum[sB][sA] / pairHits[sB][sA]) : 0.0f;
					if (avgAB > 0.05f && avgAB > avgBA) {
						outerInnerPairs.push_back({ sA, sB });
						shellIsOuterRole[sA] = 1u;
					} else if (avgBA > 0.05f && avgBA > avgAB) {
						outerInnerPairs.push_back({ sB, sA });
						shellIsOuterRole[sB] = 1u;
					}
				}
			}
		}

		// =====================================================================
		// Run Requested Scenarios
		// =====================================================================
		nlohmann::json jMetrics;
		jMetrics["cook"] = {
			{ "renderVerts", cooked.renderVertexCount },
			{ "activeRenderVerts", cooked.activeRenderVertexCount },
			{ "activeSimCount", cooked.activeSimCount },
			{ "freeSimCount", cooked.freeSimCount },
			{ "pinnedSimCount", cooked.pinnedSimCount },
			{ "shellCount", cooked.shellCount },
			{ "collapsedSlaves", cooked.collapsedSlaveShellCount },
			{ "signedLayerCount", cooked.signedLayerConstraintCount },
			{ "usedProxy", cooked.usedProxyMesh },
			{ "usedSelfColMask", cooked.usedSelfColMask },
			{ "selfColMaskActivePct", cooked.selfColMaskActivePct },
			{ "selfColCellSize", cooked.selfColCellSize },
			{ "stretchConstraints", cooked.stretchConstraintCount },
			{ "bendConstraints", cooked.bendConstraintCount },
			{ "petticoatRadii", cooked.petticoat.valid ? nlohmann::json::array({ cooked.petticoat.radiusTop, cooked.petticoat.radiusMid, cooked.petticoat.radiusHem }) : nlohmann::json::array({ 0.0f, 0.0f, 0.0f }) }
		};
		jMetrics["cook"]["proxyFidelity"] = {
			{ "maxBindDist", precompDiag.proxyFidelity.maxBindDist },
			{ "meanBindDist", precompDiag.proxyFidelity.meanBindDist },
			{ "slaveMaxOffset", precompDiag.proxyFidelity.slaveMaxOffset },
			{ "worstNormalAlign", precompDiag.proxyFidelity.worstNormalAlign }
		};
		jMetrics["scenarios"] = nlohmann::json::object();

		std::vector<ClothOffline::SimParticleStateGPU> finalParticles;
		std::vector<ClothOffline::OutputVertexGPU> finalOutput;
		std::vector<Nif::float4> finalBones;
		ClothOffline::ColliderRigState finalColliders{};
		ScenarioEvalResult finalEval{};
		Nif::Transform finalPelvisDelta{};
		Nif::float3 finalWindWorld{};
		bool finalWaterActive = false;
		bool finalBlastActive = false;
		bool finalBenchActive = false;
		float finalActiveBenchZ = -1e5f;
		bool finalWallActive = false;
		Nif::float3 finalScenBoundsMin{ -32.0f, -32.0f, 0.0f };
		Nif::float3 finalScenBoundsMax{ 32.0f, 32.0f, 128.0f };
		std::vector<uint8_t> rgbScratch;

		constexpr float kDt = 1.0f / 60.0f;
		const float subDt = kDt / static_cast<float>(substeps);
		const float overfitFrac = std::max(colliderScale - 1.0f, 0.0f) / std::max(colliderScale, 0.01f);
		const float solverFeatureFlags =
			(substeppedInertia ? 1.0f : 0.0f) +
			(antiTunnel ? 2.0f : 0.0f) +
			(trapUnwind ? 4.0f : 0.0f);

		for (const auto& scen : scenarios) {
			SkeletonPoseState pose;
			pose.Init(skelNif);

			ClothDiag::JitterHistoryTracker jitterTracker;
			jitterTracker.Reset(cooked.simParticles, kDt);

			Nif::Transform prevRoot{};
			Nif::float3 pettiSmoothedHem{};
			bool hasPettiState = false;
			float simTime = 0.0f;
			double totalGpuUs = 0.0;
			uint32_t gpuSampleCount = 0;

			std::vector<ClothOffline::SimParticleStateGPU> prevIdleParticles;
			double staticDispSqSum = 0.0;
			uint64_t staticDispCount = 0;
			float staticMaxDisp = 0.0f;

			const bool fixedHumanoidBounds = (scen == "showcase" || scen == "sit" || scen == "crouch");
			bool hasLockedBounds = fixedHumanoidBounds;
			Nif::float3 scenBoundsMin{ -32.0f, -32.0f, 0.0f };
			Nif::float3 scenBoundsMax{ 32.0f, 32.0f, 128.0f };

			const uint32_t totalFrames = frames + 1u;  // frame 0 = reset, frames 1..frames = simulate
			for (uint32_t f = 0; f < totalFrames; ++f) {
				const bool resetSim = (f == 0);
				const float prevSimTime = simTime;
				if (!resetSim) simTime += kDt;

				ScenarioEvalResult eval{};
				pose.EvaluateScenario(scen, f, kDt, eval);

				Nif::float3 windWorld = eval.windWorld;
				float windGust = eval.windGust;
				if (windSpeedOverride >= 0.0f) {
					const float ang = windDirRotating ? (simTime * 0.6f) : (windDirDeg * 3.14159265f / 180.0f);
					windWorld = { std::cos(ang) * windSpeedOverride, std::sin(ang) * windSpeedOverride, 0.0f };
					windGust = windGustOverride;
				} else if (windGustExplicit && std::hypot(windWorld.x, windWorld.y) > 0.1f) {
					windGust = windGustOverride;
				}

				const Nif::Transform curRoot = eval.rootWorld;
				const Nif::Transform invRoot = curRoot.Invert();
				Nif::Transform deltaRoot{};
				if (!resetSim) deltaRoot = invRoot * prevRoot;
				prevRoot = curRoot;

				// Pelvis delta for custom cloth bones not present in skeleton_female.nif
				Nif::Transform pelvisDelta{};
				{
					auto bit = pose.bindActorLocal.find("npc pelvis [pelv]");
					auto cit = pose.curActorLocal.find("npc pelvis [pelv]");
					if (bit != pose.bindActorLocal.end() && cit != pose.curActorLocal.end()) {
						pelvisDelta = cit->second * bit->second.Invert();
					}
				}

				std::vector<Nif::float4> boneMatrices(static_cast<size_t>(boneCount) * 3u);
				for (size_t b = 0; b < shape->bones.size(); ++b) {
					const auto& lname = shapeBoneLower[b];
					Nif::Transform animLocal = shapeBoneInvS2B[b];
					auto cit = pose.curActorLocal.find(lname);
					auto bit = pose.bindActorLocal.find(lname);
					if (cit != pose.curActorLocal.end() && bit != pose.bindActorLocal.end()) {
						const Nif::Transform deltaFromBind = cit->second * bit->second.Invert();
						animLocal = deltaFromBind * shapeBoneInvS2B[b];
					} else {
						animLocal = pelvisDelta * shapeBoneInvS2B[b];
					}
					const Nif::Transform boneMat = animLocal * shape->bones[b].skinToBone;
					PackTransform3x4(boneMat, &boneMatrices[b * 3u]);
				}
				if (shape->bones.empty()) {
					PackTransform3x4(Nif::Transform{}, &boneMatrices[0]);
				}

				{
					D3D11_MAPPED_SUBRESOURCE mapped{};
					if (SUCCEEDED(ctx->Map(curBonesBuf.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
						std::memcpy(mapped.pData, boneMatrices.data(), boneMatrices.size() * sizeof(Nif::float4));
						ctx->Unmap(curBonesBuf.Get(), 0);
					}
				}

				ClothOffline::ColliderRigState colliders{};
				if (rigDef) {
					ClothOffline::EvaluateColliderRigOffline(*rigDef, pose.curActorLocal, colliderScale, colliders);
				}

				const auto& mat = cookCfg.material;
				float gravityMult = mat.gravityScale;
				float dampingVal = mat.damping;
				float windMult = mat.windScale;
				float bendComp = mat.bendCompliance;
				float frictionVal = mat.friction;
				if (wetnessVal > 0.001f) {
					const float w = std::clamp(wetnessVal, 0.0f, 1.0f);
					gravityMult *= (1.0f + 0.45f * w);
					dampingVal += 1.25f * w;
					windMult *= (1.0f - 0.55f * w);
					bendComp *= (1.0f + 0.85f * w);
					frictionVal = std::clamp(frictionVal + 0.25f * w, 0.0f, 0.95f);
				}

				const Nif::float3 gravLocal = invRoot.RotateVector({ 0.0f, 0.0f, -ClothOffline::kSkyrimGravityUnits * gravityMult });
				const Nif::float3 windLocal = invRoot.RotateVector({
					windWorld.x * windMult,
					windWorld.y * windMult,
					windWorld.z * windMult
				});

				ClothOffline::SimFrameCB fd{};
				PackTransform3x4(deltaRoot, fd.DeltaRootLocal);
				fd.GravityLocal = { gravLocal.x, gravLocal.y, gravLocal.z, dampingVal };
				fd.WindLocal = { windLocal.x, windLocal.y, windLocal.z, windGust };
				fd.SolverParams0 = { kDt, subDt, mat.inertiaScale, ClothOffline::kMaxInertiaStepUnits };
				fd.SolverParams1 = { mat.dragCoeff, mat.liftCoeff, mat.animDrive, ClothOffline::kMaxClothSpeedUnits };
				fd.CollideParams = { mat.maxDistScale, mat.backstopStrength, margin, frictionVal };
				fd.FloorAndTime = { colliders.floorLocalZ, simTime, prevSimTime, mat.tetherSlack };
				fd.Counts[0] = cooked.activeSimCount;
				fd.Counts[1] = cooked.renderVertexCount;
				fd.Counts[2] = boneCount;
				fd.Counts[3] = colliders.capsuleCount;
				fd.Flags[0] = resetSim ? 1u : 0u;
				fd.Flags[1] = 0u;
				fd.Flags[2] = 0u;
				fd.Flags[3] = 1u;  // compactFinalize
				fd.FusedParams = { mat.stretchCompliance, bendComp, seamFade, overfitFrac };
				fd.BatchCounts[0] = static_cast<uint32_t>(cooked.stretchBatches.size());
				fd.BatchCounts[1] = static_cast<uint32_t>(cooked.bendBatches.size());
				fd.BatchCounts[2] = cooked.activeRenderVertexCount;
				fd.BatchCounts[3] = substeps;
				fd.BoneSlice[0] = 0u;
				fd.BoneSlice[1] = 0u;
				fd.BoneSlice[2] = colliders.capsuleCount;
				fd.BoneSlice[3] = 0u;
				if (colliders.capsuleCount > 0)
					std::memcpy(fd.Capsules, colliders.capsules.data(), colliders.capsuleCount * sizeof(ClothOffline::TaperedCapsuleGPU));

				const bool waterActive = (waterZ > -1e4f);
				fd.WaterParams = waterActive
					? Nif::float4{ waterZ, 520.0f, 6.5f, 1.0f }
					: Nif::float4{ -1e5f, 0.0f, 0.0f, 0.0f };

				uint32_t envPlaneCount = 0;
				bool benchActive = false;
				float activeBenchZ = -1e5f;
				if (seatZ > -1e4f) {
					fd.EnvPlanes[envPlaneCount++] = { 0.0f, 0.0f, 1.0f, seatZ };
					benchActive = true;
					activeBenchZ = seatZ;
				} else if (eval.hasAutoSeatPlane) {
					fd.EnvPlanes[envPlaneCount++] = { 0.0f, 0.0f, 1.0f, eval.autoSeatPlaneZ };
					benchActive = true;
					activeBenchZ = eval.autoSeatPlaneZ;
				}
				const bool wallActive = (wallY > -1e4f);
				if (wallActive && envPlaneCount < ClothOffline::kMaxEnvPlanes) {
					fd.EnvPlanes[envPlaneCount++] = { 0.0f, 1.0f, 0.0f, wallY };
				}
				fd.BoneSlice[1] = envPlaneCount;

				bool blastActive = false;
				int activeBlastAge = 0;
				float activeBlastStr = 0.0f;
				Nif::float3 activeBlastDir{ 0.0f, 0.0f, 0.0f };
				if (blastFrame >= 0 && static_cast<int>(f) >= blastFrame && static_cast<int>(f) < blastFrame + 15) {
					blastActive = true;
					activeBlastAge = static_cast<int>(f) - blastFrame;
					activeBlastStr = blastStrength;
					activeBlastDir = blastDir;
				} else if (eval.hasAutoBlast) {
					blastActive = true;
					activeBlastAge = eval.autoBlastAge;
					activeBlastStr = eval.autoBlastStrength;
					activeBlastDir = eval.autoBlastDir;
				}
				if (blastActive) {
					const float decay = std::clamp(1.0f - static_cast<float>(activeBlastAge) / 15.0f, 0.0f, 1.0f);
					const float effStr = activeBlastStr * decay * decay;
					const float dLen = std::sqrt(ClothOffline::detail::LenSq3(activeBlastDir));
					Nif::float3 unitDir{ 0.0f, 0.0f, 0.0f };
					if (dLen > 1e-3f) {
						unitDir = { activeBlastDir.x / dLen, activeBlastDir.y / dLen, activeBlastDir.z / dLen };
					}
					Nif::float3 originLocal = (colliders.bodyCenterLocal.w > 0.5f)
						? Nif::float3{ colliders.bodyCenterLocal.x, colliders.bodyCenterLocal.y, colliders.bodyCenterLocal.z }
						: Nif::float3{ 0.0f, 0.0f, 70.0f };
					if (dLen > 0.25f) {
						originLocal.x -= unitDir.x * 35.0f;
						originLocal.y -= unitDir.y * 35.0f;
						originLocal.z -= unitDir.z * 15.0f;
					}
					fd.ClothForcePosRadius[0] = { originLocal.x, originLocal.y, originLocal.z, 300.0f };
					fd.ClothForceDirStrength[0] = { unitDir.x, unitDir.y, unitDir.z, effStr };
					fd.BoneSlice[3] = 1u;
				}

				fd.ClothPetticoatParams = {
					0.0f,
					solverFeatureFlags,
					cooked.signedLayerConstraintCount > 0 ? 1.0f : 0.0f,
					static_cast<float>(colliders.bodyCoreCapsuleCount)
				};
				fd.ClothBodyCenter = colliders.bodyCenterLocal;

				if (mat.petticoatStrength > 0.001f && cooked.petticoat.valid) {
					auto getLoc = [&](const char* nm, Nif::float3 fb) -> Nif::float3 {
						auto it = pose.curActorLocal.find(ClothOffline::detail::ToLowerCopy(nm));
						return it != pose.curActorLocal.end() ? it->second.translate : fb;
					};
					const Nif::float3 pelvisLocal = getLoc("NPC Pelvis [Pelv]", { 0.0f, 0.0f, 70.0f });
					const Nif::float3 lCalf = getLoc("NPC L Calf [LClf]", pelvisLocal);
					const Nif::float3 rCalf = getLoc("NPC R Calf [RClf]", pelvisLocal);
					const Nif::float3 kneeMid = ClothOffline::detail::Scale3(ClothOffline::detail::Add3(lCalf, rCalf), 0.5f);
					const float strideXY = std::hypot(lCalf.x - rCalf.x, lCalf.y - rCalf.y);
					const float hemZ = std::max(pelvisLocal.z + cooked.petticoat.zOffsetHem, colliders.floorLocalZ + 4.0f);
					const Nif::float3 targetHem{
						pelvisLocal.x + (kneeMid.x - pelvisLocal.x) * 0.70f,
						pelvisLocal.y + (kneeMid.y - pelvisLocal.y) * 0.70f,
						hemZ
					};
					if (resetSim || !hasPettiState) {
						pettiSmoothedHem = targetHem;
						hasPettiState = true;
					} else {
						const float alpha = std::clamp(1.0f - std::exp(-10.0f * kDt), 0.0f, 1.0f);
						pettiSmoothedHem.x += (targetHem.x - pettiSmoothedHem.x) * alpha;
						pettiSmoothedHem.y += (targetHem.y - pettiSmoothedHem.y) * alpha;
						pettiSmoothedHem.z += (targetHem.z - pettiSmoothedHem.z) * alpha;
					}
					float effStiff = std::clamp(mat.petticoatStrength, 0.0f, 1.0f);
					float effFull = std::clamp(mat.petticoatFullness, 0.5f, 1.5f);
					if (eval.sittingOrSneaking) {
						effStiff *= 0.30f;
						effFull *= 0.78f;
					}
					const float stridePad = 0.20f * std::max(0.0f, strideXY - 12.0f);
					const Nif::float3 pTop{ pelvisLocal.x, pelvisLocal.y, pelvisLocal.z + cooked.petticoat.zOffsetTop };
					const Nif::float3 pHem = pettiSmoothedHem;
					const Nif::float3 pMid = ClothOffline::detail::Scale3(ClothOffline::detail::Add3(pTop, pHem), 0.5f);
					const float rTop = std::max(cooked.petticoat.radiusTop * effFull, 3.0f);
					const float rMid = std::max((cooked.petticoat.radiusMid + stridePad * 0.5f) * effFull, 3.5f);
					const float rHem = std::max((cooked.petticoat.radiusHem + stridePad) * effFull, 4.0f);
					fd.ClothPetticoatCapsules[0].P0Radius0 = { pTop.x, pTop.y, pTop.z, rTop };
					fd.ClothPetticoatCapsules[0].P1Radius1 = { pMid.x, pMid.y, pMid.z, rMid };
					fd.ClothPetticoatCapsules[1].P0Radius0 = { pMid.x, pMid.y, pMid.z, rMid };
					fd.ClothPetticoatCapsules[1].P1Radius1 = { pHem.x, pHem.y, pHem.z, rHem };
					fd.ClothPetticoatParams.x = effStiff;
				}
				const uint32_t effScStride = (selfColStride > 0u) ? selfColStride : ((selfColMode == 1u) ? 2u : 1u);
				fd.ClothSelfColParams = { selfColThickness, selfColFriction, selfColStiffness, cooked.selfColCellSize };
				fd.ClothSelfColCounts[0] = selfColMode;
				fd.ClothSelfColCounts[1] = static_cast<uint32_t>(cooked.clothTriangles.size());
				fd.ClothSelfColCounts[2] = effScStride;
				fd.ClothSelfColCounts[3] = 0u;

				{
					D3D11_MAPPED_SUBRESOURCE mapped{};
					if (SUCCEEDED(ctx->Map(cbBuf.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
						std::memcpy(mapped.pData, &fd, sizeof(fd));
						ctx->Unmap(cbBuf.Get(), 0);
					}
				}

				ID3D11Buffer* cbs[1] = { cbBuf.Get() };
				ctx->CSSetConstantBuffers(0, 1, cbs);
				ID3D11UnorderedAccessView* nullUav[1] = { nullptr };
				ID3D11ShaderResourceView* nullSrvs[9] = {};

				ctx->Begin(qDisjoint.Get());
				ctx->End(qStart.Get());

				// 1. ClothSimulateFusedCS
				{
					ID3D11ShaderResourceView* srvs[9] = {
						simRestSrv.Get(), curBonesSrv.Get(), stretchSrv.Get(), bendSrv.Get(),
						stretchBatchSrv.Get(), bendBatchSrv.Get(), signedLayerSrv.Get(),
						triSrv.Get(), selfColDataSrv.Get()
					};
					ID3D11UnorderedAccessView* uavs[1] = { particleUav.Get() };
					ctx->CSSetShader(fusedCS.Get(), nullptr, 0);
					ctx->CSSetShaderResources(0, 9, srvs);
					ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
					ctx->Dispatch(1, 1, 1);
					ctx->CSSetUnorderedAccessViews(0, 1, nullUav, nullptr);
					ctx->CSSetShaderResources(0, 9, nullSrvs);
				}

				// 1b. Multi-workgroup tiled Point-Triangle self-collision (Mode 2)
				if (!resetSim && selfColMode == 2u && !cooked.clothTriangles.empty()) {
					const uint32_t groups = (cooked.activeSimCount + 63u) / 64u;
					for (uint32_t scIter = 0u; scIter < 2u; ++scIter) {
						ID3D11ShaderResourceView* scSrvs[4] = {
							particleSrv.Get(), simRestSrv.Get(), triSrv.Get(), selfColDataSrv.Get()
						};
						ID3D11UnorderedAccessView* scratchUav[1] = { selfColScratchUav.Get() };
						ctx->CSSetShader(selfColTriCS.Get(), nullptr, 0);
						ctx->CSSetShaderResources(0, 4, scSrvs);
						ctx->CSSetUnorderedAccessViews(0, 1, scratchUav, nullptr);
						ctx->Dispatch(groups, 1, 1);
						ctx->CSSetUnorderedAccessViews(0, 1, nullUav, nullptr);
						ctx->CSSetShaderResources(0, 4, nullSrvs);

						ID3D11ShaderResourceView* apSrvs[1] = { selfColScratchSrv.Get() };
						ID3D11UnorderedAccessView* pUav[1] = { particleUav.Get() };
						ctx->CSSetShader(selfColApplyCS.Get(), nullptr, 0);
						ctx->CSSetShaderResources(0, 1, apSrvs);
						ctx->CSSetUnorderedAccessViews(0, 1, pUav, nullptr);
						ctx->Dispatch(groups, 1, 1);
						ctx->CSSetUnorderedAccessViews(0, 1, nullUav, nullptr);
						ctx->CSSetShaderResources(0, 1, nullSrvs);
					}
				}

				// 2. ClothProxyNormalsCS (when proxy active)
				if (cooked.usedProxyMesh) {
					ID3D11ShaderResourceView* srvs[4] = {
						simRestSrv.Get(), particleSrv.Get(), triSrv.Get(), proxyAdjSrv.Get()
					};
					ID3D11UnorderedAccessView* uavs[1] = { proxyFrameUav.Get() };
					ctx->CSSetShader(proxyNormalsCS.Get(), nullptr, 0);
					ctx->CSSetShaderResources(0, 4, srvs);
					ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
					ctx->Dispatch((cooked.activeSimCount + 63u) / 64u, 1, 1);
					ctx->CSSetUnorderedAccessViews(0, 1, nullUav, nullptr);
					ctx->CSSetShaderResources(0, 4, nullSrvs);
				}

				// 3. ClothFinalizeCS
				if (cooked.activeRenderVertexCount > 0) {
					ID3D11ShaderResourceView* srvs[8] = {
						renderRestSrv.Get(), particleSrv.Get(), triSrv.Get(), renderAdjSrv.Get(),
						curBonesSrv.Get(), activeRenderIdxSrv.Get(), simRestSrv.Get(), proxyFrameSrv.Get()
					};
					ID3D11UnorderedAccessView* uavs[1] = { outputUav.Get() };
					ctx->CSSetShader(finalizeCS.Get(), nullptr, 0);
					ctx->CSSetShaderResources(0, 8, srvs);
					ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
					ctx->Dispatch((cooked.activeRenderVertexCount + 63u) / 64u, 1, 1);
					ctx->CSSetUnorderedAccessViews(0, 1, nullUav, nullptr);
					ctx->CSSetShaderResources(0, 8, nullSrvs);
				}

				ctx->End(qEnd.Get());
				ctx->End(qDisjoint.Get());

				if (!resetSim) {
					D3D11_QUERY_DATA_TIMESTAMP_DISJOINT disj{};
					UINT64 t0 = 0, t1 = 0;
					while (ctx->GetData(qDisjoint.Get(), &disj, sizeof(disj), 0) == S_FALSE) {}
					while (ctx->GetData(qStart.Get(), &t0, sizeof(t0), 0) == S_FALSE) {}
					while (ctx->GetData(qEnd.Get(), &t1, sizeof(t1), 0) == S_FALSE) {}
					if (!disj.Disjoint && disj.Frequency > 0 && t1 >= t0) {
						totalGpuUs += (static_cast<double>(t1 - t0) * 1e6) / static_cast<double>(disj.Frequency);
						++gpuSampleCount;
					}
				}

				// Sample static jitter & oscillation history over last 30 frames of scenario
				const uint32_t jitterStart = (totalFrames > 32u) ? (totalFrames - 32u) : 1u;
				if (f >= jitterStart) {
					std::vector<ClothOffline::SimParticleStateGPU> curP;
					ReadbackBuffer(device.Get(), ctx.Get(), particleBuf.Get(), cooked.activeSimCount, curP);
					jitterTracker.PushFrame(curP);
					if (!prevIdleParticles.empty()) {
						for (uint32_t a = 0; a < cooked.activeSimCount; ++a) {
							if (curP[a].Pos.w <= 0.0f) continue;
							const float dx = curP[a].Pos.x - prevIdleParticles[a].Pos.x;
							const float dy = curP[a].Pos.y - prevIdleParticles[a].Pos.y;
							const float dz = curP[a].Pos.z - prevIdleParticles[a].Pos.z;
							const float d2 = dx * dx + dy * dy + dz * dz;
							staticDispSqSum += d2;
							++staticDispCount;
							staticMaxDisp = std::max(staticMaxDisp, std::sqrt(d2));
						}
					}
					prevIdleParticles = std::move(curP);
				}

				const bool isLastFrame = (f + 1u == totalFrames);
				const bool shouldDump = hasFrameDump && (f % frameStride == 0);

				std::vector<ClothOffline::OutputVertexGPU> frameOutput;
				if (shouldDump || isLastFrame) {
					ReadbackBuffer(device.Get(), ctx.Get(), outputBuf.Get(), cooked.renderVertexCount, frameOutput);
				}

				if (shouldDump) {
					std::vector<Nif::float3> fPos, fTargetPos, fNorm;
					std::vector<uint8_t> fIsFree;
					uint32_t fNan = 0;
					DecodeClothOutput(cooked, frameOutput, boneMatrices, boneCount, fPos, fTargetPos, fNorm, fIsFree, fNan);

					for (auto& em : extraMeshes) {
						EvaluateSkinnedExtraMesh(em, pose, pelvisDelta);
					}

					if (!hasLockedBounds) {
						Nif::float3 bMin{ FLT_MAX, FLT_MAX, FLT_MAX }, bMax{ -FLT_MAX, -FLT_MAX, -FLT_MAX };
						auto expandPts = [&](const std::vector<Nif::float3>& pts) {
							for (const auto& p : pts) {
								bMin.x = std::min(bMin.x, p.x); bMin.y = std::min(bMin.y, p.y); bMin.z = std::min(bMin.z, p.z);
								bMax.x = std::max(bMax.x, p.x); bMax.y = std::max(bMax.y, p.y); bMax.z = std::max(bMax.z, p.z);
							}
						};
						expandPts(fPos);
						for (const auto& em : extraMeshes) expandPts(em.curPos);
						scenBoundsMin = { bMin.x - 8.0f, bMin.y - 8.0f, std::min(bMin.z - 4.0f, 0.0f) };
						scenBoundsMax = { bMax.x + 8.0f, bMax.y + 8.0f, bMax.z + 6.0f };
						hasLockedBounds = true;
					}

					std::vector<Nif::float3>* heatPtr = &defaultHeatColor;
					std::vector<Nif::float3> frameHeat;
					if (needsHeatmapView) {
						frameHeat = defaultHeatColor;
						for (uint32_t vi = 0; vi < cooked.renderVertexCount; ++vi) {
							if (!fIsFree[vi]) continue;
							const auto& p = fPos[vi];
							for (uint32_t ci = 0; ci < colliders.capsuleCount; ++ci) {
								const Nif::float3 p0{ colliders.capsules[ci].P0Radius0.x, colliders.capsules[ci].P0Radius0.y, colliders.capsules[ci].P0Radius0.z };
								const Nif::float3 p1{ colliders.capsules[ci].P1Radius1.x, colliders.capsules[ci].P1Radius1.y, colliders.capsules[ci].P1Radius1.z };
								const float r0 = colliders.capsules[ci].P0Radius0.w;
								const float r1 = colliders.capsules[ci].P1Radius1.w;
								const Nif::float3 seg = ClothOffline::detail::Sub3(p1, p0);
								const float len2 = ClothOffline::detail::LenSq3(seg);
								const float t = len2 > 1e-6f ? std::clamp(ClothOffline::detail::Dot3(ClothOffline::detail::Sub3(p, p0), seg) / len2, 0.0f, 1.0f) : 0.0f;
								const Nif::float3 cl = ClothOffline::detail::Add3(p0, ClothOffline::detail::Scale3(seg, t));
								if (ClothOffline::detail::Dist3(p, cl) < std::lerp(r0, r1, t)) {
									frameHeat[vi] = { 1.0f, 0.08f, 0.72f };
									break;
								}
							}
						}
						heatPtr = &frameHeat;
					}

					std::vector<Nif::float3> frameCrumpleColors;
					if (needsCrumpleView) {
						const auto vc = ClothDiag::ComputeFrameVertCrumple(cooked, precompDiag, fPos, fTargetPos, fIsFree);
						frameCrumpleColors.resize(cooked.renderVertexCount);
						for (uint32_t vi = 0; vi < cooked.renderVertexCount; ++vi) {
							frameCrumpleColors[vi] = fIsFree[vi] ? CrumpleColor(vc[vi]) : Nif::float3{ 0.12f, 0.15f, 0.24f };
						}
					}

					Canvas canvas(dumpWidth, dumpHeight, 18, 20, 26);
					OverlayPlaneMarkers planes{ waterActive, waterZ, benchActive, activeBenchZ };
					RenderCompositeFrame(
						canvas, panelViews, panelSize,
						fPos, fNorm, clothBaseColor, *heatPtr, needsCrumpleView ? &frameCrumpleColors : nullptr, cooked.renderTriangles,
						extraMeshes, scenBoundsMin, scenBoundsMax,
						showColliders ? &colliders : nullptr, planes,
						eval.phaseLabel, f, frames,
						windWorld, waterActive, wetnessVal, blastActive, benchActive, wallActive);

					if (dumpRawStream.is_open()) {
						const size_t pixCount = static_cast<size_t>(dumpWidth) * dumpHeight;
						rgbScratch.resize(pixCount * 3u);
						for (size_t i = 0; i < pixCount; ++i) {
							rgbScratch[i * 3 + 0] = canvas.rgba[i * 4 + 0];
							rgbScratch[i * 3 + 1] = canvas.rgba[i * 4 + 1];
							rgbScratch[i * 3 + 2] = canvas.rgba[i * 4 + 2];
						}
						dumpRawStream.write(reinterpret_cast<const char*>(rgbScratch.data()), static_cast<std::streamsize>(rgbScratch.size()));
					}
					if (!dumpFramesDir.empty()) {
						char fname[32]{};
						std::snprintf(fname, sizeof(fname), "frame_%04u.png", dumpedFrameCount);
						std::string fErr;
						SavePngRgbaWic(dumpFramesDir / fname, dumpWidth, dumpHeight, canvas.rgba, fErr);
					}
					++dumpedFrameCount;
				}

				if (isLastFrame) {
					ReadbackBuffer(device.Get(), ctx.Get(), particleBuf.Get(), cooked.activeSimCount, finalParticles);
					finalOutput = std::move(frameOutput);
					finalBones = std::move(boneMatrices);
					finalColliders = colliders;
					finalEval = eval;
					finalPelvisDelta = pelvisDelta;
					finalWindWorld = windWorld;
					finalWaterActive = waterActive;
					finalBlastActive = blastActive;
					finalBenchActive = benchActive;
					finalActiveBenchZ = activeBenchZ;
					finalWallActive = wallActive;
					finalScenBoundsMin = scenBoundsMin;
					finalScenBoundsMax = scenBoundsMax;
				}
			}

			// Compute final deformed render positions (sim output for cloth verts, CPU skinning for rigid verts)
			std::vector<Nif::float3> renderPos, renderTargetPos, renderNorm;
			std::vector<uint8_t> renderIsFree;
			uint32_t nanCount = 0;
			DecodeClothOutput(cooked, finalOutput, finalBones, boneCount, renderPos, renderTargetPos, renderNorm, renderIsFree, nanCount);

			// Evaluate objective quality metrics + deep 5-part diagnostic suite
			double sagSum = 0.0;
			uint32_t freeVertsTotal = 0;
			uint32_t oppositeTrapVerts = 0;
			const Nif::float3 pelvisC{ finalColliders.bodyCenterLocal.x, finalColliders.bodyCenterLocal.y, finalColliders.bodyCenterLocal.z };

			for (uint32_t vi = 0; vi < cooked.renderVertexCount; ++vi) {
				if (!renderIsFree[vi]) continue;
				++freeVertsTotal;
				const auto& p = renderPos[vi];
				const auto& tp = renderTargetPos[vi];
				sagSum += (p.z - tp.z);

				// Opposite-side trap check (lower skirt)
				if (finalColliders.bodyCenterLocal.w > 0.5f && tp.z < pelvisC.z + 4.0f) {
					const float rx = tp.x - pelvisC.x, ry = tp.y - pelvisC.y;
					const float rLen = std::hypot(rx, ry);
					if (rLen > 7.0f) {
						const float cx = p.x - pelvisC.x, cy = p.y - pelvisC.y;
						const float cLen = std::hypot(cx, cy);
						if (cLen > 0.01f) {
							const float dotXY = (rx * cx + ry * cy) / (rLen * cLen);
							if (dotXY < -0.5f) ++oppositeTrapVerts;
						}
					}
				}
			}

			std::vector<float> vertPenDepth;
			std::vector<uint8_t> vertLayerClip;
			const auto scenDiag = ClothDiag::EvaluateScenarioDiagnostics(
				cooked, cookCfg, precompDiag, jitterTracker, finalColliders,
				outerInnerPairs, shellIsOuterRole, finalParticles,
				renderPos, renderTargetPos, renderIsFree,
				vertPenDepth, vertLayerClip);
			const auto selfColDiag = ClothDiag::ComputeSelfCollisionMetrics(cooked, finalParticles, selfColThickness);

			// Stretch ratio & seam ballooning from finalParticles
			float maxStretchRatio = 1.0f;
			for (const auto& sc : cooked.stretchConstraints) {
				if (sc.RestLength <= 1e-4f) continue;
				const Nif::float3 p0{ finalParticles[sc.V0].Pos.x, finalParticles[sc.V0].Pos.y, finalParticles[sc.V0].Pos.z };
				const Nif::float3 p1{ finalParticles[sc.V1].Pos.x, finalParticles[sc.V1].Pos.y, finalParticles[sc.V1].Pos.z };
				maxStretchRatio = std::max(maxStretchRatio, ClothOffline::detail::Dist3(p0, p1) / sc.RestLength);
			}
			float seamBalloonDist = 0.0f;
			for (uint32_t a = 0; a < cooked.activeSimCount; ++a) {
				if (finalParticles[a].Pos.w <= 0.0f) continue;
				if (cooked.simParticles[a].TetherData.x < 6.0f) {
					const Nif::float3 p{ finalParticles[a].Pos.x, finalParticles[a].Pos.y, finalParticles[a].Pos.z };
					const Nif::float3 tp{ finalParticles[a].TargetPos.x, finalParticles[a].TargetPos.y, finalParticles[a].TargetPos.z };
					seamBalloonDist = std::max(seamBalloonDist, ClothOffline::detail::Dist3(p, tp));
				}
			}

			const float staticRmsDisp = staticDispCount > 0 ? static_cast<float>(std::sqrt(staticDispSqSum / static_cast<double>(staticDispCount))) : 0.0f;
			const float meanSagZ = freeVertsTotal > 0 ? static_cast<float>(sagSum / static_cast<double>(freeVertsTotal)) : 0.0f;
			const double avgGpuUs = gpuSampleCount > 0 ? (totalGpuUs / static_cast<double>(gpuSampleCount)) : 0.0;

			nlohmann::json jPairClips = nlohmann::json::array();
			for (const auto& spc : scenDiag.layerClipByShellPair) {
				jPairClips.push_back({
					{ "outerShell", spc.outerShell },
					{ "innerShell", spc.innerShell },
					{ "verts", spc.verts },
					{ "pct", spc.pct }
				});
			}
			nlohmann::json jZoneClips = nlohmann::json::object();
			for (const auto& [z, cnt] : scenDiag.layerClipByZone) {
				jZoneClips[z] = cnt;
			}

			jMetrics["scenarios"][scen] = {
				{ "nanVerts", nanCount },
				{ "staticRmsDisp", staticRmsDisp },
				{ "staticMaxDisp", staticMaxDisp },
				{ "bodyPenetrationVerts", scenDiag.bodyPenVerts },
				{ "maxBodyPenDepth", scenDiag.maxBodyPenDepth },
				{ "bodyPenetrationByCapsule", ClothDiag::CapsuleHitsToJson(scenDiag.bodyPenetrationByCapsule) },
				{ "layerClipVerts", scenDiag.layerClipVerts },
				{ "layerClipPct", scenDiag.layerClipPct },
				{ "layerClipByShellPair", jPairClips },
				{ "layerClipByZone", jZoneClips },
				{ "oppositeSideTrappedVerts", oppositeTrapVerts },
				{ "meanSagZ", meanSagZ },
				{ "maxStretchRatio", maxStretchRatio },
				{ "seamBalloonDist", seamBalloonDist },
				{ "avgFrameGpuUs", avgGpuUs },
				{ "jitter", {
					{ "signFlipHz", scenDiag.jitter.jitterSignFlipHz },
					{ "jitterVerts", scenDiag.jitter.jitterVerts },
					{ "accelRms", scenDiag.jitter.accelRms }
				}},
				{ "limiters", {
					{ "maxDistClampPct", scenDiag.maxDistClampPct },
					{ "tetherClampPct", scenDiag.tetherClampPct },
					{ "speedClampVerts", scenDiag.speedClampVerts },
					{ "constraintFightVerts", scenDiag.constraintFightVerts }
				}},
				{ "crumple", {
					{ "buckledEdgePct", scenDiag.buckledEdgePct },
					{ "minEdgeRatio", scenDiag.minEdgeRatio },
					{ "simMeanDihedralDeltaDeg", scenDiag.simMeanDihedralDeltaDeg },
					{ "simP95DihedralDeltaDeg", scenDiag.simP95DihedralDeltaDeg },
					{ "simSharpCreasePct", scenDiag.simSharpCreasePct },
					{ "renderMeanDihedralDeltaDeg", scenDiag.renderMeanDihedralDeltaDeg },
					{ "renderP95DihedralDeltaDeg", scenDiag.renderP95DihedralDeltaDeg },
					{ "renderSharpCreasePct", scenDiag.renderSharpCreasePct },
					{ "collapsedTriPct", scenDiag.collapsedTriPct },
					{ "minTriAreaRatio", scenDiag.minTriAreaRatio },
					{ "flippedNormalPct", scenDiag.flippedNormalPct },
					{ "normalRoughnessRatio", scenDiag.normalRoughnessRatio },
					{ "crumpleScore", scenDiag.crumpleScore },
					{ "crumpleSource", scenDiag.crumpleSource }
				}},
				{ "silhouette", {
					{ "ratioTop", scenDiag.silhouetteRatioTop },
					{ "ratioMid", scenDiag.silhouetteRatioMid },
					{ "ratioHem", scenDiag.silhouetteRatioHem }
				}},
				{ "seamContinuity", {
					{ "maxAngleJumpDeg", scenDiag.seamMaxAngleJumpDeg },
					{ "meanAngleJumpDeg", scenDiag.seamMeanAngleJumpDeg },
					{ "maxStretchRatio", scenDiag.seamMaxStretchRatio }
				}},
				{ "selfCollision", {
					{ "mode", scModeName(selfColMode) },
					{ "thickness", selfColThickness },
					{ "friction", selfColFriction },
					{ "stiffness", selfColStiffness },
					{ "stride", (selfColStride > 0u) ? selfColStride : ((selfColMode == 2u) ? 2u : 1u) },
					{ "maskActivePct", selfColDiag.maskActivePct },
					{ "selfIntersectTris", selfColDiag.selfIntersectTris },
					{ "totalParticipatingTris", selfColDiag.totalParticipatingTris },
					{ "selfIntersectTriPct", selfColDiag.selfIntersectTriPct },
					{ "selfProximityVerts", selfColDiag.selfProximityVerts },
					{ "selfProximityPct", selfColDiag.selfProximityPct }
				}},
				{ "suggestions", ClothDiag::SuggestionsToJson(scenDiag.suggestions) }
			};

			std::cout << "[" << scen << "] nan=" << nanCount
			          << ", staticRms=" << std::fixed << std::setprecision(4) << staticRmsDisp
			          << ", bodyPen=" << scenDiag.bodyPenVerts << " (max " << std::setprecision(2) << scenDiag.maxBodyPenDepth << "u)"
			          << ", layerClip=" << scenDiag.layerClipVerts << " (" << std::setprecision(1) << scenDiag.layerClipPct << "%)"
			          << ", oppTrap=" << oppositeTrapVerts
			          << ", sagZ=" << std::setprecision(2) << meanSagZ
			          << ", maxStretch=" << std::setprecision(3) << maxStretchRatio
			          << ", gpuUs=" << std::setprecision(1) << avgGpuUs << "\n";
			std::cout << "  diag: crumple=" << std::setprecision(1) << scenDiag.crumpleScore
			          << " (" << scenDiag.crumpleSource << ", buckle=" << scenDiag.buckledEdgePct
			          << "%, rough=" << std::setprecision(2) << scenDiag.normalRoughnessRatio << "x)"
			          << ", jitter=" << std::setprecision(2) << scenDiag.jitter.jitterSignFlipHz << "Hz (" << scenDiag.jitter.jitterVerts << "v)"
			          << ", seamMax=" << std::setprecision(1) << scenDiag.seamMaxAngleJumpDeg << "deg"
			          << ", sc=" << scModeName(selfColMode)
			          << "(isect=" << selfColDiag.selfIntersectTris << "/" << std::setprecision(1) << selfColDiag.selfIntersectTriPct << "%"
			          << ", prox=" << std::setprecision(1) << selfColDiag.selfProximityPct << "%"
			          << ", mask=" << std::setprecision(0) << selfColDiag.maskActivePct << "%)";
			if (!scenDiag.bodyPenetrationByCapsule.empty()) {
				std::cout << ", topCap=" << scenDiag.bodyPenetrationByCapsule.front().label
				          << "(" << scenDiag.bodyPenetrationByCapsule.front().verts << "v)";
			}
			if (!scenDiag.suggestions.empty()) {
				const auto& topSug = scenDiag.suggestions.front();
				std::cout << ", topSug=" << topSug.code << "@" << topSug.zone;
			}
			std::cout << "\n";

			// Render final scenario composite PNG & UV diagnostic atlases if requested
			if (&scen == &scenarios.back()) {
				if (!renderPath.empty()) {
					for (auto& em : extraMeshes) {
						EvaluateSkinnedExtraMesh(em, pose, finalPelvisDelta);
					}

					Nif::float3 bMin = finalScenBoundsMin;
					Nif::float3 bMax = finalScenBoundsMax;
					if (!fixedHumanoidBounds) {
						bMin = { FLT_MAX, FLT_MAX, FLT_MAX };
						bMax = { -FLT_MAX, -FLT_MAX, -FLT_MAX };
						for (const auto& p : renderPos) {
							bMin.x = std::min(bMin.x, p.x); bMin.y = std::min(bMin.y, p.y); bMin.z = std::min(bMin.z, p.z);
							bMax.x = std::max(bMax.x, p.x); bMax.y = std::max(bMax.y, p.y); bMax.z = std::max(bMax.z, p.z);
						}
						for (const auto& em : extraMeshes) {
							for (const auto& p : em.curPos) {
								bMin.x = std::min(bMin.x, p.x); bMin.y = std::min(bMin.y, p.y); bMin.z = std::min(bMin.z, p.z);
								bMax.x = std::max(bMax.x, p.x); bMax.y = std::max(bMax.y, p.y); bMax.z = std::max(bMax.z, p.z);
							}
						}
					}

					std::vector<Nif::float3> colHeat(cooked.renderVertexCount);
					std::vector<Nif::float3> colCrumple(cooked.renderVertexCount);
					for (uint32_t vi = 0; vi < cooked.renderVertexCount; ++vi) {
						if (vertPenDepth[vi] > 0.0f) {
							colHeat[vi] = { 1.0f, 0.08f, 0.72f };  // bright magenta = body penetration
						} else if (vertLayerClip[vi]) {
							colHeat[vi] = { 1.0f, 0.55f, 0.05f };  // orange = layer clipping
						} else {
							colHeat[vi] = HeatmapColor(cooked.renderFreeWeights[vi]);
						}
						colCrumple[vi] = renderIsFree[vi] ? CrumpleColor(scenDiag.vertCrumple[vi]) : Nif::float3{ 0.12f, 0.15f, 0.24f };
					}

					Canvas canvas(dumpWidth, dumpHeight, 18, 20, 26);
					OverlayPlaneMarkers planes{ finalWaterActive, waterZ, finalBenchActive, finalActiveBenchZ };
					std::vector<Nif::float3> dispPos, dispNorm;
					std::vector<SkinnedExtraMesh> dispExtras;
					ClothOffline::ColliderRigState dispColliders{};
					const bool useDispYaw = (std::abs(finalEval.rootYawRad) > 1e-4f);
					if (useDispYaw) {
						const Nif::float3 piv{ finalColliders.bodyCenterLocal.x, finalColliders.bodyCenterLocal.y, finalColliders.bodyCenterLocal.z };
						ApplyDisplayYawToScene(finalEval.rootYawRad, piv, renderPos, renderNorm, extraMeshes, finalColliders,
							dispPos, dispNorm, dispExtras, dispColliders);
					}
					RenderCompositeFrame(
						canvas, panelViews, panelSize,
						useDispYaw ? dispPos : renderPos, useDispYaw ? dispNorm : renderNorm,
						clothBaseColor, colHeat, &colCrumple, cooked.renderTriangles,
						useDispYaw ? dispExtras : extraMeshes, bMin, bMax,
						showColliders ? (useDispYaw ? &dispColliders : &finalColliders) : nullptr, planes,
						finalEval.phaseLabel, frames, frames,
						finalWindWorld, finalWaterActive, wetnessVal, finalBlastActive, finalBenchActive, finalWallActive);
					std::string rErr;
					SavePngRgbaWic(renderPath, dumpWidth, dumpHeight, canvas.rgba, rErr);
				}

				if (!outDiagUvPath.empty() || !outDiagUvPreviewPath.empty()) {
					std::vector<float> vertBodyPenNorm(cooked.renderVertexCount, 0.0f);
					std::vector<float> vertJitterNorm(cooked.renderVertexCount, 0.0f);
					for (uint32_t vi = 0; vi < cooked.renderVertexCount; ++vi) {
						vertBodyPenNorm[vi] = std::clamp(vertPenDepth[vi] / 1.5f, 0.0f, 1.0f);
						const auto& rv = cooked.renderVerts[vi];
						if (!renderIsFree[vi]) continue;
						if (cooked.usedProxyMesh && rv.ProxyBary.w > 0.5f && rv.ActiveSimIdx < cooked.clothTriangles.size()) {
							const auto& tr = cooked.clothTriangles[rv.ActiveSimIdx];
							const float u = rv.ProxyBary.x, v = rv.ProxyBary.y, w = 1.0f - u - v;
							const float j0 = (tr.V0 < scenDiag.jitter.perSimJitterNorm.size()) ? scenDiag.jitter.perSimJitterNorm[tr.V0] : 0.0f;
							const float j1 = (tr.V1 < scenDiag.jitter.perSimJitterNorm.size()) ? scenDiag.jitter.perSimJitterNorm[tr.V1] : 0.0f;
							const float j2 = (tr.V2 < scenDiag.jitter.perSimJitterNorm.size()) ? scenDiag.jitter.perSimJitterNorm[tr.V2] : 0.0f;
							vertJitterNorm[vi] = std::clamp(w * j0 + u * j1 + v * j2, 0.0f, 1.0f);
						} else if (!cooked.usedProxyMesh && rv.ActiveSimIdx < scenDiag.jitter.perSimJitterNorm.size()) {
							vertJitterNorm[vi] = scenDiag.jitter.perSimJitterNorm[rv.ActiveSimIdx];
						}
					}
					std::vector<uint8_t> diagUvRgba, diagUvPreviewRgba;
					ClothDiag::RenderDiagUvAtlas(
						1024u, cooked.renderUVs, cooked.renderTriangles,
						vertBodyPenNorm, vertLayerClip, scenDiag.vertCrumple, vertJitterNorm,
						diagUvRgba, diagUvPreviewRgba);

					StampTextOnRgba(diagUvPreviewRgba, 1024u, 1024u, 10, 10, "BODYPEN", 2, 255, 110, 110);
					StampTextOnRgba(diagUvPreviewRgba, 1024u, 1024u, 522, 10, "LAYERCLIP", 2, 255, 180, 90);
					StampTextOnRgba(diagUvPreviewRgba, 1024u, 1024u, 10, 522, "CRUMPLE", 2, 120, 235, 255);
					StampTextOnRgba(diagUvPreviewRgba, 1024u, 1024u, 522, 522, "JITTER", 2, 255, 240, 100);

					std::string uErr;
					if (!outDiagUvPath.empty())
						SavePngRgbaWic(outDiagUvPath, 1024u, 1024u, diagUvRgba, uErr);
					if (!outDiagUvPreviewPath.empty())
						SavePngRgbaWic(outDiagUvPreviewPath, 1024u, 1024u, diagUvPreviewRgba, uErr);
				}
			}
		}

		if (dumpRawStream.is_open()) {
			dumpRawStream.seekp(8, std::ios::beg);
			dumpRawStream.write(reinterpret_cast<const char*>(&dumpedFrameCount), sizeof(dumpedFrameCount));
			dumpRawStream.flush();
			dumpRawStream.close();
		}

		if (!metricsPath.empty()) {
			std::error_code ec;
			if (metricsPath.has_parent_path()) std::filesystem::create_directories(metricsPath.parent_path(), ec);
			std::ofstream out(metricsPath);
			out << jMetrics.dump(2);
		}
		return 0;
	}

	// =========================================================================
	// Subcommand: view (Interactive Win32 3D Diagnostics Viewport)
	// =========================================================================
	struct CommonSimOptions
	{
		std::filesystem::path nifPath, bodyNifPath, skelPath, xmlPath, maskPath;
		std::string shapeName, bodyShapeName;
		std::vector<std::string> rigidShapeNames;
		std::string pinModeStr = "smp";
		std::string layerModeStr = "auto";
		std::string materialArg = "wool_cape";
		bool materialExplicit = false;
		std::string colliderRigName = "cbbe_3ba";
		std::string colorModeStr = "shell";
		std::string windDirStr = "rotating";
		std::vector<std::string> pinBones;
		std::vector<std::string> scenarios = { "idle" };
		uint32_t substeps = 6;
		int proxyTargetArg = 640;
		bool showColliders = true;
		float petticoatOverride = -1.0f;
		float petticoatFullOverride = -1.0f;
		float colliderScale = 1.04f;
		float margin = 1.0f;
		float seamFade = 6.0f;
		bool substeppedInertia = true;
		bool antiTunnel = false;
		bool trapUnwind = false;
		float windSpeedOverride = -1.0f;
		float windGustOverride = 0.45f;
		bool windGustExplicit = false;
		float waterZ = -1e5f;
		float wetnessVal = 0.0f;
		int blastFrame = -1;
		float blastStrength = 1800.0f;
		Nif::float3 blastDir{ 0.0f, -1.0f, 0.2f };
		float seatZ = -1e5f;
		float wallY = -1e5f;
		std::string selfColModeStr = "off";
		float selfColThickness = 0.75f;
		float selfColFriction = 0.20f;
		float selfColStiffness = 0.50f;
		uint32_t selfColStride = 0u;  // 0 = auto (1 for point, 2 for triangle)
		float selfColSeamFade = 4.0f;
		std::filesystem::path selfColMaskPath;
	};

	bool TryParseCommonSimFlag(const std::vector<std::string>& args, size_t& i, CommonSimOptions& opt)
	{
		const auto& a = args[i];
		auto next = [&]() -> std::string { return (i + 1 < args.size()) ? args[++i] : std::string{}; };
		if (a == "--nif") { opt.nifPath = next(); return true; }
		if (a == "--body-nif") { opt.bodyNifPath = next(); return true; }
		if (a == "--body-shape") { opt.bodyShapeName = next(); return true; }
		if (a == "--rigid-shapes") { opt.rigidShapeNames = SplitComma(next()); return true; }
		if (a == "--shape") { opt.shapeName = next(); return true; }
		if (a == "--skeleton") { opt.skelPath = next(); return true; }
		if (a == "--xml") { opt.xmlPath = next(); return true; }
		if (a == "--mask") { opt.maskPath = next(); return true; }
		if (a == "--pin-mode") { opt.pinModeStr = next(); return true; }
		if (a == "--pin-bones") { opt.pinBones = SplitComma(next()); return true; }
		if (a == "--layer-mode") { opt.layerModeStr = next(); return true; }
		if (a == "--material") { opt.materialArg = next(); opt.materialExplicit = true; return true; }
		if (a == "--petticoat") { opt.petticoatOverride = std::stof(next()); return true; }
		if (a == "--petticoat-fullness") { opt.petticoatFullOverride = std::stof(next()); return true; }
		if (a == "--substeps") { opt.substeps = std::clamp<uint32_t>(std::stoul(next()), 1u, 12u); return true; }
		if (a == "--scenario") { opt.scenarios = SplitComma(next()); return true; }
		if (a == "--collider-rig") { opt.colliderRigName = next(); return true; }
		if (a == "--collider-scale") { opt.colliderScale = std::stof(next()); return true; }
		if (a == "--margin") { opt.margin = std::stof(next()); return true; }
		if (a == "--seam-fade") { opt.seamFade = std::stof(next()); return true; }
		if (a == "--substepped-inertia") { opt.substeppedInertia = (std::stoi(next()) != 0); return true; }
		if (a == "--anti-tunnel") { opt.antiTunnel = (std::stoi(next()) != 0); return true; }
		if (a == "--trap-unwind") { opt.trapUnwind = (std::stoi(next()) != 0); return true; }
		if (a == "--show-colliders") { opt.showColliders = (std::stoi(next()) != 0); return true; }
		if (a == "--color-mode") { opt.colorModeStr = next(); return true; }
		if (a == "--wind-speed") { opt.windSpeedOverride = std::stof(next()); return true; }
		if (a == "--wind-dir") { opt.windDirStr = next(); return true; }
		if (a == "--wind-gust") { opt.windGustOverride = std::clamp(std::stof(next()), 0.0f, 1.0f); opt.windGustExplicit = true; return true; }
		if (a == "--water-z") { opt.waterZ = std::stof(next()); return true; }
		if (a == "--wetness") { opt.wetnessVal = std::clamp(std::stof(next()), 0.0f, 1.0f); return true; }
		if (a == "--blast-frame") { opt.blastFrame = std::stoi(next()); return true; }
		if (a == "--blast-strength") { opt.blastStrength = std::stof(next()); return true; }
		if (a == "--blast-dir") {
			const auto toks = SplitComma(next());
			if (toks.size() >= 3) {
				opt.blastDir = { std::stof(toks[0]), std::stof(toks[1]), std::stof(toks[2]) };
			}
			return true;
		}
		if (a == "--seat-z") { opt.seatZ = std::stof(next()); return true; }
		if (a == "--wall-y") { opt.wallY = std::stof(next()); return true; }
		if (a == "--proxy-target") { opt.proxyTargetArg = std::stoi(next()); return true; }
		if (a == "--self-col-mode") { opt.selfColModeStr = next(); return true; }
		if (a == "--self-col-thickness") { opt.selfColThickness = std::max(0.0f, std::stof(next())); return true; }
		if (a == "--self-col-friction") { opt.selfColFriction = std::clamp(std::stof(next()), 0.0f, 1.0f); return true; }
		if (a == "--self-col-stiffness") { opt.selfColStiffness = std::clamp(std::stof(next()), 0.0f, 1.0f); return true; }
		if (a == "--self-col-stride") { opt.selfColStride = std::clamp<uint32_t>(std::stoul(next()), 0u, 12u); return true; }
		if (a == "--self-col-mask") { opt.selfColMaskPath = next(); return true; }
		if (a == "--self-col-seam-fade") { opt.selfColSeamFade = std::max(0.0f, std::stof(next())); return true; }
		return false;
	}

	std::filesystem::path GetExeDirectory()
	{
		wchar_t buf[MAX_PATH]{};
		const DWORD len = GetModuleFileNameW(nullptr, buf, MAX_PATH);
		if (len > 0 && len < MAX_PATH) {
			return std::filesystem::path(buf).parent_path();
		}
		return std::filesystem::current_path();
	}

	std::string FormatBendSci(float v)
	{
		if (v <= 0.0f) return "0";
		const int exp = static_cast<int>(std::floor(std::log10(v)));
		const float mant = v / std::pow(10.0f, static_cast<float>(exp));
		char buf[32]{};
		std::snprintf(buf, sizeof(buf), "%.1fe%d", mant, exp);
		return buf;
	}

	enum class ViewMode { Outfit = 0, Shells = 1, Crumple = 2, Heatmap = 3, UvDiag = 4, SelfCol = 5 };

	enum class UiAction
	{
		None = 0,
		ViewOutfit,
		ViewShells,
		ViewCrumple,
		ViewHeatmap,
		ViewUvDiag,
		ViewSelfCol,
		Scen0, Scen1, Scen2, Scen3, Scen4, Scen5, Scen6, Scen7, Scen8,
		PlayPause,
		Step,
		Reset,
		ToggleColl,
		ToggleBody,
		ToggleWind,
		ToggleWater,
		CycleWet,
		Blast,
		BendDown,
		BendUp,
		PettiDown,
		PettiUp,
		CycleSelfCol,
		SelfColThickDown,
		SelfColThickUp,
		Shot
	};

	struct UiButtonRect
	{
		int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
		UiAction action = UiAction::None;
		std::string label;
		bool active = false;
		uint8_t ar = 20, ag = 118, ab = 168;
		uint8_t br = 85, bg = 215, bb = 255;
	};

	struct ScenarioEntry
	{
		const char* id;
		const char* label;
	};

	constexpr ScenarioEntry kViewScenarios[9] = {
		{ "idle",           "IDLE" },
		{ "wind",           "WIND" },
		{ "walk",           "WALK" },
		{ "run",            "RUN" },
		{ "sprint_spin180", "SPIN180" },
		{ "turn180",        "TURN180" },
		{ "sit",            "SIT" },
		{ "crouch",         "CROUCH" },
		{ "showcase",       "SHOWCASE" },
	};

	constexpr int kViewTopBarH = 28;
	constexpr int kViewBotBarH = 28;

	std::vector<UiButtonRect> BuildViewToolbars(
		uint32_t width,
		uint32_t height,
		ViewMode viewMode,
		int activeScenIdx,
		bool paused,
		bool showColliders,
		bool showBody,
		bool windActive,
		bool waterActive,
		float wetnessVal,
		bool blastActive,
		uint32_t selfColMode)
	{
		std::vector<UiButtonRect> btns;
		const int w = static_cast<int>(width);
		const int h = static_cast<int>(height);
		const int scale = (w >= 1140) ? 2 : 1;
		const int padX = (scale == 2) ? 4 : 3;
		const int gap = (scale == 2) ? 4 : 3;
		const int pillH = (scale == 2) ? 22 : 18;
		const int topY0 = (kViewTopBarH - pillH) / 2;
		const int botY0 = (h - kViewBotBarH) + (kViewBotBarH - pillH) / 2;

		auto measureW = [&](const std::string& s) -> int {
			return static_cast<int>(s.size()) * 6 * scale - scale + padX * 2;
		};

		// Top bar left: View Mode pills
		int lx = 6;
		const struct { UiAction act; const char* lbl; ViewMode vm; } viewDefs[] = {
			{ UiAction::ViewOutfit,  "OUTFIT",   ViewMode::Outfit },
			{ UiAction::ViewShells,  "SHELLS",   ViewMode::Shells },
			{ UiAction::ViewCrumple, "CRUMPLE",  ViewMode::Crumple },
			{ UiAction::ViewHeatmap, "HEATMAP",  ViewMode::Heatmap },
			{ UiAction::ViewUvDiag,  "UV DIAG",  ViewMode::UvDiag },
			{ UiAction::ViewSelfCol, "SELF-COL", ViewMode::SelfCol },
		};
		for (const auto& vd : viewDefs) {
			const int bw = measureW(vd.lbl);
			btns.push_back({ lx, topY0, lx + bw, topY0 + pillH, vd.act, vd.lbl, viewMode == vd.vm, 20, 118, 178, 85, 215, 255 });
			lx += bw + gap;
		}

		// Top bar right: Scenario pills (1..9)
		int totalRightW = 0;
		for (int i = 0; i < 9; ++i) {
			totalRightW += measureW(kViewScenarios[i].label) + (i > 0 ? gap : 0);
		}
		int rx = std::max(lx + 8, w - 6 - totalRightW);
		for (int i = 0; i < 9; ++i) {
			const int bw = measureW(kViewScenarios[i].label);
			const UiAction act = static_cast<UiAction>(static_cast<int>(UiAction::Scen0) + i);
			btns.push_back({ rx, topY0, rx + bw, topY0 + pillH, act, kViewScenarios[i].label, activeScenIdx == i, 34, 102, 162, 95, 200, 255 });
			rx += bw + gap;
		}

		// Bottom bar: Controls
		struct BotDef
		{
			UiAction act;
			const char* lbl;
			bool active;
			uint8_t ar, ag, ab;
			uint8_t br, bg, bb;
		};
		const BotDef botDefs[] = {
			{ UiAction::PlayPause,   paused ? "PLAY" : "PAUSE", true,
			  static_cast<uint8_t>(paused ? 150 : 26), static_cast<uint8_t>(paused ? 92 : 112), static_cast<uint8_t>(paused ? 24 : 72),
			  static_cast<uint8_t>(paused ? 255 : 85), static_cast<uint8_t>(paused ? 190 : 225), static_cast<uint8_t>(paused ? 75 : 145) },
			{ UiAction::Step,        "STEP",   false, 40, 50, 70, 90, 110, 140 },
			{ UiAction::Reset,       "RESET",  false, 40, 50, 70, 90, 110, 140 },
			{ UiAction::ToggleColl,  "COLL",   showColliders, 26, 98, 86, 85, 220, 165 },
			{ UiAction::ToggleBody,  "BODY",   showBody,      26, 98, 86, 85, 220, 165 },
			{ UiAction::ToggleWind,  "WIND",   windActive,    24, 98, 152, 85, 205, 255 },
			{ UiAction::ToggleWater, "WATER",  waterActive,   24, 98, 152, 85, 205, 255 },
			{ UiAction::CycleWet,    "WET",    wetnessVal > 0.01f, 24, 98, 152, 85, 205, 255 },
			{ UiAction::Blast,       "BLAST",  blastActive,   170, 70, 28, 255, 145, 80 },
			{ UiAction::BendDown,    "BEND-",  false, 40, 50, 70, 90, 110, 140 },
			{ UiAction::BendUp,      "BEND+",  false, 40, 50, 70, 90, 110, 140 },
			{ UiAction::PettiDown,   "PETTI-", false, 40, 50, 70, 90, 110, 140 },
			{ UiAction::PettiUp,     "PETTI+", false, 40, 50, 70, 90, 110, 140 },
			{ UiAction::CycleSelfCol, (selfColMode == 1u) ? "SC:PT" : ((selfColMode == 2u) ? "SC:TRI" : "SC:OFF"), selfColMode != 0u, 22, 116, 138, 88, 228, 240 },
			{ UiAction::SelfColThickDown, "THK-", false, 40, 50, 70, 90, 110, 140 },
			{ UiAction::SelfColThickUp,   "THK+", false, 40, 50, 70, 90, 110, 140 },
			{ UiAction::Shot,        "SHOT",   false, 40, 50, 70, 90, 110, 140 },
		};
		int bx = 6;
		for (const auto& bd : botDefs) {
			const int bw = measureW(bd.lbl);
			btns.push_back({ bx, botY0, bx + bw, botY0 + pillH, bd.act, bd.lbl, bd.active, bd.ar, bd.ag, bd.ab, bd.br, bd.bg, bd.bb });
			bx += bw + gap;
		}
		return btns;
	}

	void DrawViewToolbars(Canvas& canvas, const std::vector<UiButtonRect>& btns, int hoverX, int hoverY)
	{
		const int w = static_cast<int>(canvas.width);
		const int h = static_cast<int>(canvas.height);
		const int scale = (w >= 1140) ? 2 : 1;
		const int padX = (scale == 2) ? 4 : 3;

		canvas.FillRect(0, 0, w, kViewTopBarH - 1, 15, 18, 25);
		canvas.FillRect(0, kViewTopBarH - 1, w, kViewTopBarH, 52, 62, 80);

		canvas.FillRect(0, h - kViewBotBarH + 1, w, h, 15, 18, 25);
		canvas.FillRect(0, h - kViewBotBarH, w, h - kViewBotBarH + 1, 52, 62, 80);

		for (const auto& b : btns) {
			if (b.x1 > w) continue;
			const bool hovered = (hoverX >= b.x0 && hoverX < b.x1 && hoverY >= b.y0 && hoverY < b.y1);
			uint8_t fr = b.active ? b.ar : (hovered ? 46 : 30);
			uint8_t fg = b.active ? b.ag : (hovered ? 56 : 36);
			uint8_t fb = b.active ? b.ab : (hovered ? 76 : 50);
			uint8_t sr = b.active ? b.br : (hovered ? 115 : 64);
			uint8_t sg = b.active ? b.bg : (hovered ? 148 : 74);
			uint8_t sb = b.active ? b.bb : (hovered ? 190 : 96);
			uint8_t tr = b.active ? 255 : (hovered ? 242 : 202);
			uint8_t tg = b.active ? 255 : (hovered ? 246 : 212);
			uint8_t tb = b.active ? 255 : (hovered ? 255 : 228);

			canvas.FillRect(b.x0, b.y0, b.x1, b.y1, fr, fg, fb);
			canvas.StrokeRect(b.x0, b.y0, b.x1, b.y1, sr, sg, sb);
			const int ty = b.y0 + ((b.y1 - b.y0) - 7 * scale) / 2;
			DrawText5x7(canvas, b.x0 + padX, ty, b.label, scale, tr, tg, tb);
		}
	}

	void DrawViewHudCard(
		Canvas& canvas,
		int panelW,
		std::string_view phaseLabel,
		uint32_t frame,
		bool paused,
		double fps,
		double gpuUs,
		const ClothDiag::ScenarioDiagResult& diag,
		float bendCompliance,
		float petticoatStrength,
		float wetnessVal,
		uint32_t selfColMode,
		float selfColThickness,
		const ClothDiag::SelfCollisionMetrics& selfColDiag)
	{
		const int scale = (panelW >= 960) ? 2 : 1;
		const int lineH = 7 * scale + (scale == 2 ? 4 : 3);
		const int padX = (scale == 2) ? 8 : 6;
		const int padY = (scale == 2) ? 7 : 5;

		struct HudLine { std::string text; uint8_t r, g, b; };
		std::vector<HudLine> lines;
		lines.reserve(6);

		{
			char buf[96]{};
			std::snprintf(buf, sizeof(buf), "SCEN: %.*s  F %04u  %3.0f FPS  %.0f US%s",
				static_cast<int>(phaseLabel.size()), phaseLabel.data(),
				frame, fps, gpuUs, paused ? "  PAUSED" : "");
			lines.push_back({ buf, 130, 220, 255 });
		}
		{
			char buf[96]{};
			std::snprintf(buf, sizeof(buf), "CRUMPLE: %.1f (%s)  ROUGH %.2fX  SIMCR %.1f%%",
				diag.crumpleScore, diag.crumpleSource.c_str(), diag.normalRoughnessRatio, diag.simSharpCreasePct);
			const bool bad = diag.crumpleScore >= 35.0f;
			const bool warn = diag.crumpleScore >= 12.0f;
			lines.push_back({ buf,
				static_cast<uint8_t>(bad ? 255 : (warn ? 255 : 135)),
				static_cast<uint8_t>(bad ? 110 : (warn ? 215 : 235)),
				static_cast<uint8_t>(bad ? 105 : (warn ? 110 : 155)) });
		}
		{
			std::string topCap = "NONE";
			if (!diag.bodyPenetrationByCapsule.empty()) {
				topCap = diag.bodyPenetrationByCapsule.front().label;
				if (topCap.size() > 14) topCap.resize(14);
			}
			char buf[96]{};
			std::snprintf(buf, sizeof(buf), "LAYER CLIP: %uV (%.1f%%) | BODY PEN: %uV (%s)",
				diag.layerClipVerts, diag.layerClipPct, diag.bodyPenVerts, topCap.c_str());
			const bool warn = (diag.layerClipVerts > 0 || diag.bodyPenVerts > 0);
			lines.push_back({ buf,
				static_cast<uint8_t>(warn ? 255 : 215),
				static_cast<uint8_t>(warn ? 195 : 225),
				static_cast<uint8_t>(warn ? 115 : 235) });
		}
		{
			char buf[96]{};
			std::snprintf(buf, sizeof(buf), "JITTER: %.2f HZ | SEAM: %.0f DEG",
				diag.jitter.jitterSignFlipHz, diag.seamMaxAngleJumpDeg);
			lines.push_back({ buf, 210, 222, 238 });
		}
		{
			const std::string bendStr = FormatBendSci(bendCompliance);
			char buf[96]{};
			std::snprintf(buf, sizeof(buf), "BEND: %s | PETTI: %.2f | WET: %.2f",
				bendStr.c_str(), petticoatStrength, wetnessVal);
			lines.push_back({ buf, 185, 225, 245 });
		}
		{
			const char* scLbl = (selfColMode == 1u) ? "PT" : ((selfColMode == 2u) ? "TRI" : "OFF");
			char buf[96]{};
			std::snprintf(buf, sizeof(buf), "SC: %s THK %.2f | ISECT %.1f%% PROX %.1f%%",
				scLbl, selfColThickness, selfColDiag.selfIntersectTriPct, selfColDiag.selfProximityPct);
			lines.push_back({ buf, 155, 232, 232 });
		}
		{
			std::string sugStr = "SUGG: NONE (CLEAN)";
			uint8_t sr = 135, sg = 235, sb = 155;
			if (!diag.suggestions.empty()) {
				const auto& top = diag.suggestions.front();
				sugStr = "SUGG: " + top.code + " @ " + top.zone;
				if (top.severity == "critical") { sr = 255; sg = 115; sb = 110; }
				else if (top.severity == "warn") { sr = 255; sg = 215; sb = 105; }
				else { sr = 160; sg = 215, sb = 255; }
			}
			lines.push_back({ sugStr, sr, sg, sb });
		}

		size_t maxChars = 0;
		for (const auto& ln : lines) maxChars = std::max(maxChars, ln.text.size());
		const int cardX = 10;
		const int cardY = kViewTopBarH + 8;
		const int maxCardW = std::max(200, panelW - 20);
		const int cardW = std::min(maxCardW, padX * 2 + static_cast<int>(maxChars) * 6 * scale - scale);
		const int cardH = padY * 2 + static_cast<int>(lines.size()) * lineH - (scale == 2 ? 4 : 3);

		canvas.BlendRect(cardX, cardY, cardX + cardW, cardY + cardH, 10, 13, 20, 0.80f);
		canvas.StrokeRect(cardX, cardY, cardX + cardW, cardY + cardH, 58, 72, 98);

		for (size_t li = 0; li < lines.size(); ++li) {
			const int ty = cardY + padY + static_cast<int>(li) * lineH;
			DrawText5x7(canvas, cardX + padX, ty, lines[li].text, scale, lines[li].r, lines[li].g, lines[li].b);
		}
	}

	int RunView(const std::vector<std::string>& args)
	{
		CommonSimOptions opt;
		std::string viewModeStr = "outfit";
		bool viewModeExplicit = false;
		uint32_t autoExitFrames = 0;
		std::filesystem::path screenshotPath;

		for (size_t i = 0; i < args.size(); ++i) {
			if (TryParseCommonSimFlag(args, i, opt)) continue;
			const auto& a = args[i];
			auto next = [&]() -> std::string { return (i + 1 < args.size()) ? args[++i] : std::string{}; };
			if (a == "--view-mode") { viewModeStr = next(); viewModeExplicit = true; }
			else if (a == "--auto-exit-frames") { autoExitFrames = std::stoul(next()); }
			else if (a == "--screenshot") { screenshotPath = next(); }
		}

		if (opt.nifPath.empty() || opt.shapeName.empty() || opt.skelPath.empty()) {
			std::cerr << "Error: --nif, --shape, and --skeleton are required for view\n";
			return 1;
		}

		ViewMode viewMode = ViewMode::Outfit;
		{
			const std::string vm = ClothOffline::detail::ToLowerCopy(viewModeExplicit ? viewModeStr : opt.colorModeStr);
			if (vm == "shells" || vm == "shell") viewMode = ViewMode::Shells;
			else if (vm == "crumple") viewMode = ViewMode::Crumple;
			else if (vm == "heatmap") viewMode = ViewMode::Heatmap;
			else if (vm == "uvdiag" || vm == "uv") viewMode = ViewMode::UvDiag;
			else if (vm == "selfcol" || vm == "self-col" || vm == "sc") viewMode = ViewMode::SelfCol;
			else viewMode = ViewMode::Outfit;
		}

		const bool windDirRotating = (ClothOffline::detail::ToLowerCopy(opt.windDirStr) == "rotating");
		float windDirDeg = 0.0f;
		if (!windDirRotating) {
			try { windDirDeg = std::stof(opt.windDirStr); } catch (...) { windDirDeg = 0.0f; }
		}

		const auto repoRoot = FindRepoRoot();
		const auto featureDir = repoRoot / "features" / "Cloth Simulation";
		const auto shadersDir = featureDir / "Shaders";
		const auto materials = ClothOffline::LoadMaterialsJson(featureDir / "ClothSimulation" / "Materials" / "DefaultMaterials.json");
		const auto rigs = ClothOffline::LoadHumanoidRigsJson(featureDir / "ClothSimulation" / "Colliders" / "HumanoidRigs.json");

		Nif::NifFile nif, bodyNif, skelNif;
		std::string err;
		if (!Nif::LoadNif(opt.nifPath, nif, err)) { std::cerr << "NIF error: " << err << "\n"; return 1; }
		if (!Nif::LoadNif(opt.skelPath, skelNif, err)) { std::cerr << "Skeleton NIF error: " << err << "\n"; return 1; }
		if (!opt.bodyNifPath.empty()) {
			if (!Nif::LoadNif(opt.bodyNifPath, bodyNif, err)) { std::cerr << "Body NIF error: " << err << "\n"; return 1; }
		}

		const Nif::ShapeData* shape = nif.FindShapeByName(opt.shapeName);
		if (!shape) { std::cerr << "Shape '" << opt.shapeName << "' not found in " << opt.nifPath.string() << "\n"; return 1; }

		std::vector<SkinnedExtraMesh> extraMeshes;
		if (!opt.bodyShapeName.empty()) {
			const Nif::NifFile& bSrc = opt.bodyNifPath.empty() ? nif : bodyNif;
			const Nif::ShapeData* bShape = bSrc.FindShapeByName(opt.bodyShapeName);
			if (!bShape) { std::cerr << "Body shape '" << opt.bodyShapeName << "' not found\n"; return 1; }
			SkinnedExtraMesh bm;
			if (!BuildSkinnedExtraMesh(*bShape, { 0.86f, 0.74f, 0.66f }, bm, err)) {
				std::cerr << "Body shape decode failed: " << err << "\n";
				return 1;
			}
			extraMeshes.push_back(std::move(bm));
		}
		for (const auto& rName : opt.rigidShapeNames) {
			const Nif::ShapeData* rShape = nif.FindShapeByName(rName);
			if (!rShape) continue;
			SkinnedExtraMesh rm;
			if (BuildSkinnedExtraMesh(*rShape, { 0.17f, 0.20f, 0.28f }, rm, err)) {
				extraMeshes.push_back(std::move(rm));
			}
		}

		ClothOffline::CookConfig cookCfg{};
		cookCfg.pinMode = ClothOffline::ParsePinMode(opt.pinModeStr);
		cookCfg.layerCouplingMode = ClothOffline::ParseLayerCouplingMode(opt.layerModeStr);
		cookCfg.pinBones = opt.pinBones;
		if (opt.proxyTargetArg <= 0) {
			cookCfg.enableProxyMesh = false;
		} else {
			cookCfg.enableProxyMesh = true;
			cookCfg.proxyTargetParticles = std::clamp<uint32_t>(static_cast<uint32_t>(opt.proxyTargetArg), 256u, 960u);
		}

		if (!opt.xmlPath.empty()) {
			ClothOffline::SmpXmlProfile prof{};
			if (ClothOffline::LoadSmpXmlFile(opt.xmlPath, prof)) {
				cookCfg.smpDynamicBones = prof.dynamicClothBones;
				cookCfg.freeWeightThreshold = prof.freeWeightThreshold;
				if (!opt.materialExplicit) cookCfg.material = prof.material;
			}
		} else if (!shape->smpXmlPath.empty() || !nif.rootSmpXmlPath.empty()) {
			const std::string& rel = !shape->smpXmlPath.empty() ? shape->smpXmlPath : nif.rootSmpXmlPath;
			const auto autoXml = TryResolveModRelativePath(opt.nifPath, rel);
			if (!autoXml.empty()) {
				ClothOffline::SmpXmlProfile prof{};
				if (ClothOffline::LoadSmpXmlFile(autoXml, prof)) {
					cookCfg.smpDynamicBones = prof.dynamicClothBones;
					cookCfg.freeWeightThreshold = prof.freeWeightThreshold;
					if (!opt.materialExplicit) cookCfg.material = prof.material;
				}
			}
		}

		if (opt.materialExplicit) {
			std::filesystem::path matPath(opt.materialArg);
			if (std::filesystem::exists(matPath)) {
				try {
					std::ifstream mf(matPath);
					nlohmann::json mj = nlohmann::json::parse(mf, nullptr, true, true);
					if (mj.contains("equipment") && mj["equipment"].is_array() && !mj["equipment"].empty()) {
						const auto& eq = mj["equipment"][0];
						const std::string baseMat = ClothOffline::detail::ToLowerCopy(eq.value("material", ""));
						if (auto mit = materials.find(baseMat); mit != materials.end()) cookCfg.material = mit->second;
						if (eq.contains("overrides") && eq["overrides"].is_object()) {
							ClothOffline::ApplyMaterialJsonFields(eq["overrides"], cookCfg.material);
						}
						cookCfg.material.name = eq.value("name", matPath.stem().string());
					} else {
						ClothOffline::ApplyMaterialJsonFields(mj, cookCfg.material);
						cookCfg.material.name = mj.value("name", matPath.stem().string());
					}
				} catch (...) {}
			} else {
				const std::string lk = ClothOffline::detail::ToLowerCopy(opt.materialArg);
				if (auto mit = materials.find(lk); mit != materials.end()) cookCfg.material = mit->second;
				else if (auto wit = materials.find("wool_cape"); wit != materials.end()) cookCfg.material = wit->second;
			}
		}
		if (opt.petticoatOverride >= 0.0f) cookCfg.material.petticoatStrength = std::clamp(opt.petticoatOverride, 0.0f, 1.0f);
		if (opt.petticoatFullOverride >= 0.0f) cookCfg.material.petticoatFullness = std::clamp(opt.petticoatFullOverride, 0.5f, 1.5f);

		if (!opt.maskPath.empty()) {
			if (!LoadPngRgbaWic(opt.maskPath, cookCfg.maskTexture, err)) {
				std::cerr << "Mask load failed: " << err << "\n";
				return 1;
			}
			cookCfg.hasMask = true;
		}
		cookCfg.selfColSeamFade = opt.selfColSeamFade;
		if (!opt.selfColMaskPath.empty()) {
			if (!LoadPngRgbaWic(opt.selfColMaskPath, cookCfg.selfColMaskTexture, err)) {
				std::cerr << "Self-collision mask load failed: " << err << "\n";
				return 1;
			}
			cookCfg.hasSelfColMask = true;
		}
		uint32_t selfColMode = 0u;
		{
			const std::string l = ClothOffline::detail::ToLowerCopy(opt.selfColModeStr);
			if (l == "point" || l == "pt" || l == "pointpoint" || l == "1") selfColMode = 1u;
			else if (l == "triangle" || l == "tri" || l == "pointtriangle" || l == "2") selfColMode = 2u;
		}
		float selfColThickness = opt.selfColThickness;

		auto cooked = ClothOffline::CookShapeOffline(*shape, cookCfg);
		if (!cooked.ok) {
			std::cerr << "Cook failed: " << cooked.error << "\n";
			return 1;
		}

		Nif::float3 pelvisBindPos{ 0.0f, 0.0f, 70.0f };
		{
			bool foundPelvis = false;
			for (const auto& b : shape->bones) {
				if (ClothOffline::detail::ContainsIC(b.name, "pelvis")) {
					pelvisBindPos = b.skinToBone.Invert().translate;
					foundPelvis = true;
					break;
				}
			}
			if (!foundPelvis) {
				double sx = 0.0, sy = 0.0, sz = 0.0;
				uint32_t cnt = 0;
				for (uint32_t vi = 0; vi < cooked.renderVertexCount; ++vi) {
					if (cooked.renderVerts[vi].PosBind.w > 0.0f) {
						sx += cooked.renderVerts[vi].PosBind.x;
						sy += cooked.renderVerts[vi].PosBind.y;
						sz += cooked.renderVerts[vi].PosBind.z;
						++cnt;
					}
				}
				if (cnt > 0) pelvisBindPos = { static_cast<float>(sx / cnt), static_cast<float>(sy / cnt), static_cast<float>(sz / cnt) };
			}
		}
		const auto precompDiag = ClothDiag::BuildPrecomputedMeshDiag(cooked, pelvisBindPos);

		std::vector<Nif::float3> clothShellColor(cooked.renderVertexCount);
		std::vector<Nif::float3> clothOutfitColor(cooked.renderVertexCount);
		std::vector<Nif::float3> defaultHeatColor(cooked.renderVertexCount);
		{
			auto insp = ClothOffline::InspectShapeOffline(*shape, cookCfg.smpDynamicBones, "");
			for (uint32_t vi = 0; vi < cooked.renderVertexCount; ++vi) {
				const uint32_t sid = cooked.renderVertShell[vi];
				clothShellColor[vi] = (sid < cooked.shellCount) ? ShellPaletteColor(sid) : Nif::float3{ 0.55f, 0.58f, 0.62f };
				const uint32_t isid = (insp.ok && vi < insp.vertShellIds.size()) ? insp.vertShellIds[vi] : 0u;
				const float zMin = (insp.ok && isid < insp.shells.size()) ? insp.shells[isid].zMin : 44.0f;
				const float zMax = (insp.ok && isid < insp.shells.size()) ? insp.shells[isid].zMax : 104.0f;
				clothOutfitColor[vi] = OutfitShellColor(isid, cooked.renderVerts[vi].PosBind.z, zMin, zMax);
				defaultHeatColor[vi] = HeatmapColor(cooked.renderFreeWeights[vi]);
			}
		}

		const ClothOffline::ColliderRigDef* rigDef = nullptr;
		if (auto rit = rigs.find(ClothOffline::detail::ToLowerCopy(opt.colliderRigName)); rit != rigs.end())
			rigDef = &rit->second;
		else if (auto crit = rigs.find("cbbe_3ba"); crit != rigs.end())
			rigDef = &crit->second;

		// D3D11 Initialization
		ComPtr<ID3D11Device> device;
		ComPtr<ID3D11DeviceContext> ctx;
		D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
		HRESULT hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_HARDWARE, nullptr, 0, &fl, 1, D3D11_SDK_VERSION, &device, nullptr, &ctx);
		if (FAILED(hr)) {
			hr = D3D11CreateDevice(nullptr, D3D_DRIVER_TYPE_WARP, nullptr, 0, &fl, 1, D3D11_SDK_VERSION, &device, nullptr, &ctx);
			if (FAILED(hr)) { std::cerr << "D3D11CreateDevice failed\n"; return 1; }
		}

		ComPtr<ID3D11ComputeShader> fusedCS, selfColTriCS, selfColApplyCS, proxyNormalsCS, finalizeCS;
		if (!CompileComputeShader(device.Get(), shadersDir / "ClothSimulation" / "ClothSimulateFusedCS.hlsl", shadersDir, fusedCS, err) ||
			!CompileComputeShader(device.Get(), shadersDir / "ClothSimulation" / "ClothSelfCollideTriCS.hlsl", shadersDir, selfColTriCS, err) ||
			!CompileComputeShader(device.Get(), shadersDir / "ClothSimulation" / "ClothSelfCollideApplyCS.hlsl", shadersDir, selfColApplyCS, err) ||
			!CompileComputeShader(device.Get(), shadersDir / "ClothSimulation" / "ClothProxyNormalsCS.hlsl", shadersDir, proxyNormalsCS, err) ||
			!CompileComputeShader(device.Get(), shadersDir / "ClothSimulation" / "ClothFinalizeCS.hlsl", shadersDir, finalizeCS, err)) {
			std::cerr << err << "\n";
			return 1;
		}

		ComPtr<ID3D11Buffer> simRestBuf, renderRestBuf, activeRenderIdxBuf, stretchBuf, stretchBatchBuf, bendBuf, bendBatchBuf, triBuf, renderAdjBuf, proxyAdjBuf, signedLayerBuf, selfColDataBuf;
		ComPtr<ID3D11ShaderResourceView> simRestSrv, renderRestSrv, activeRenderIdxSrv, stretchSrv, stretchBatchSrv, bendSrv, bendBatchSrv, triSrv, renderAdjSrv, proxyAdjSrv, signedLayerSrv, selfColDataSrv;
		ComPtr<ID3D11UnorderedAccessView> dummyUav;

		CreateStructuredBuffer(device.Get(), cooked.simParticles.data(), cooked.simParticles.size(), false, false, simRestBuf, simRestSrv, dummyUav);
		CreateStructuredBuffer(device.Get(), cooked.renderVerts.data(), cooked.renderVerts.size(), false, false, renderRestBuf, renderRestSrv, dummyUav);
		if (!cooked.activeRenderIndices.empty())
			CreateStructuredBuffer(device.Get(), cooked.activeRenderIndices.data(), cooked.activeRenderIndices.size(), false, false, activeRenderIdxBuf, activeRenderIdxSrv, dummyUav);
		else { uint32_t z = 0; CreateStructuredBuffer(device.Get(), &z, 1, false, false, activeRenderIdxBuf, activeRenderIdxSrv, dummyUav); }
		if (!cooked.stretchConstraints.empty())
			CreateStructuredBuffer(device.Get(), cooked.stretchConstraints.data(), cooked.stretchConstraints.size(), false, false, stretchBuf, stretchSrv, dummyUav);
		else { ClothOffline::EdgeConstraintGPU z{}; CreateStructuredBuffer(device.Get(), &z, 1, false, false, stretchBuf, stretchSrv, dummyUav); }
		if (!cooked.stretchBatches.empty())
			CreateStructuredBuffer(device.Get(), cooked.stretchBatches.data(), cooked.stretchBatches.size(), false, false, stretchBatchBuf, stretchBatchSrv, dummyUav);
		else { ClothOffline::ColorBatch z{}; CreateStructuredBuffer(device.Get(), &z, 1, false, false, stretchBatchBuf, stretchBatchSrv, dummyUav); }
		if (!cooked.bendConstraints.empty())
			CreateStructuredBuffer(device.Get(), cooked.bendConstraints.data(), cooked.bendConstraints.size(), false, false, bendBuf, bendSrv, dummyUav);
		else { ClothOffline::EdgeConstraintGPU z{}; CreateStructuredBuffer(device.Get(), &z, 1, false, false, bendBuf, bendSrv, dummyUav); }
		if (!cooked.bendBatches.empty())
			CreateStructuredBuffer(device.Get(), cooked.bendBatches.data(), cooked.bendBatches.size(), false, false, bendBatchBuf, bendBatchSrv, dummyUav);
		else { ClothOffline::ColorBatch z{}; CreateStructuredBuffer(device.Get(), &z, 1, false, false, bendBatchBuf, bendBatchSrv, dummyUav); }
		CreateStructuredBuffer(device.Get(), cooked.clothTriangles.data(), cooked.clothTriangles.size(), false, false, triBuf, triSrv, dummyUav);
		CreateStructuredBuffer(device.Get(), cooked.flatRenderAdjTris.data(), cooked.flatRenderAdjTris.size(), false, false, renderAdjBuf, renderAdjSrv, dummyUav);
		CreateStructuredBuffer(device.Get(), cooked.flatProxyAdjTris.data(), cooked.flatProxyAdjTris.size(), false, false, proxyAdjBuf, proxyAdjSrv, dummyUav);
		CreateStructuredBuffer(device.Get(), cooked.signedLayerConstraints.data(), cooked.signedLayerConstraints.size(), false, false, signedLayerBuf, signedLayerSrv, dummyUav);
		if (!cooked.selfColData.empty())
			CreateStructuredBuffer(device.Get(), cooked.selfColData.data(), cooked.selfColData.size(), false, false, selfColDataBuf, selfColDataSrv, dummyUav);
		else {
			Nif::float4 z{ 0.0f, 1.5f, 0.0f, 0.0f };
			CreateStructuredBuffer(device.Get(), &z, 1, false, false, selfColDataBuf, selfColDataSrv, dummyUav);
		}

		ComPtr<ID3D11Buffer> particleBuf, selfColScratchBuf, proxyFrameBuf, outputBuf, curBonesBuf, cbBuf;
		ComPtr<ID3D11ShaderResourceView> particleSrv, selfColScratchSrv, proxyFrameSrv, outputSrv, curBonesSrv;
		ComPtr<ID3D11UnorderedAccessView> particleUav, selfColScratchUav, proxyFrameUav, outputUav;

		CreateStructuredBuffer<ClothOffline::SimParticleStateGPU>(device.Get(), nullptr, cooked.activeSimCount, true, false, particleBuf, particleSrv, particleUav);
		CreateStructuredBuffer<SelfColScratchGPU>(device.Get(), nullptr, cooked.activeSimCount, true, false, selfColScratchBuf, selfColScratchSrv, selfColScratchUav);
		CreateStructuredBuffer<ClothOffline::ProxyVertexFrameGPU>(device.Get(), nullptr, cooked.activeSimCount, true, false, proxyFrameBuf, proxyFrameSrv, proxyFrameUav);
		CreateStructuredBuffer<ClothOffline::OutputVertexGPU>(device.Get(), nullptr, cooked.renderVertexCount, true, false, outputBuf, outputSrv, outputUav);
		const uint32_t boneCount = std::max(cooked.boneCount, 1u);
		CreateStructuredBuffer<Nif::float4>(device.Get(), nullptr, static_cast<size_t>(boneCount) * 3u, false, true, curBonesBuf, curBonesSrv, dummyUav);

		{
			D3D11_BUFFER_DESC cbDesc{};
			cbDesc.ByteWidth = sizeof(ClothOffline::SimFrameCB);
			cbDesc.Usage = D3D11_USAGE_DYNAMIC;
			cbDesc.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
			cbDesc.CPUAccessFlags = D3D11_CPU_ACCESS_WRITE;
			device->CreateBuffer(&cbDesc, nullptr, &cbBuf);
		}

		ComPtr<ID3D11Query> qDisjoint, qStart, qEnd;
		{
			D3D11_QUERY_DESC qd{};
			qd.Query = D3D11_QUERY_TIMESTAMP_DISJOINT;
			device->CreateQuery(&qd, &qDisjoint);
			qd.Query = D3D11_QUERY_TIMESTAMP;
			device->CreateQuery(&qd, &qStart);
			device->CreateQuery(&qd, &qEnd);
		}

		std::vector<std::string> shapeBoneLower(shape->bones.size());
		std::vector<Nif::Transform> shapeBoneInvS2B(shape->bones.size());
		for (size_t b = 0; b < shape->bones.size(); ++b) {
			shapeBoneLower[b] = ClothOffline::detail::ToLowerCopy(
				ClothOffline::detail::StripSmpAutoRenamePrefix(shape->bones[b].name));
			shapeBoneInvS2B[b] = shape->bones[b].skinToBone.Invert();
		}

		std::vector<ClothDiag::OuterInnerPair> outerInnerPairs;
		std::vector<uint8_t> shellIsOuterRole(cooked.shellCount, 0u);
		if (cooked.shellCount > 1) {
			const uint32_t rTriCount = static_cast<uint32_t>(cooked.renderTriangles.size() / 3u);
			Nif::float3 restCenter{ 0, 0, 0 };
			{
				double sx = 0, sy = 0, sz = 0; uint32_t cnt = 0;
				for (uint32_t vi = 0; vi < cooked.renderVertexCount; ++vi) {
					if (cooked.renderFreeWeights[vi] > 0.05f) {
						sx += cooked.renderVerts[vi].PosBind.x;
						sy += cooked.renderVerts[vi].PosBind.y;
						sz += cooked.renderVerts[vi].PosBind.z;
						++cnt;
					}
				}
				if (cnt > 0) restCenter = { static_cast<float>(sx / cnt), static_cast<float>(sy / cnt), static_cast<float>(sz / cnt) };
			}
			constexpr float kRestCell = 6.0f;
			std::unordered_map<ClothOffline::detail::WeldKey, std::vector<uint32_t>, ClothOffline::detail::WeldKeyHash> restGrid;
			std::vector<Nif::float3> restTriOutN(rTriCount);
			std::vector<uint32_t> restTriShell(rTriCount, ClothOffline::kInvalidSimIndex);
			for (uint32_t t = 0; t < rTriCount; ++t) {
				const uint32_t i0 = cooked.renderTriangles[t * 3 + 0];
				const uint32_t i1 = cooked.renderTriangles[t * 3 + 1];
				const uint32_t i2 = cooked.renderTriangles[t * 3 + 2];
				const uint32_t s0 = cooked.renderVertShell[i0];
				if (s0 >= cooked.shellCount) continue;
				restTriShell[t] = s0;
				const Nif::float3 p0{ cooked.renderVerts[i0].PosBind.x, cooked.renderVerts[i0].PosBind.y, cooked.renderVerts[i0].PosBind.z };
				const Nif::float3 p1{ cooked.renderVerts[i1].PosBind.x, cooked.renderVerts[i1].PosBind.y, cooked.renderVerts[i1].PosBind.z };
				const Nif::float3 p2{ cooked.renderVerts[i2].PosBind.x, cooked.renderVerts[i2].PosBind.y, cooked.renderVerts[i2].PosBind.z };
				Nif::float3 n = ClothOffline::detail::SafeNormalize(
					ClothOffline::detail::Cross3(ClothOffline::detail::Sub3(p1, p0), ClothOffline::detail::Sub3(p2, p0)), { 0, -1, 0 });
				const Nif::float3 cent = ClothOffline::detail::Scale3(ClothOffline::detail::Add3(ClothOffline::detail::Add3(p0, p1), p2), 1.0f / 3.0f);
				if (ClothOffline::detail::Dot3(n, { cent.x - restCenter.x, cent.y - restCenter.y, 0.0f }) < 0.0f)
					n = ClothOffline::detail::Scale3(n, -1.0f);
				restTriOutN[t] = n;
				const int32_t minX = static_cast<int32_t>(std::floor((std::min({ p0.x, p1.x, p2.x }) - 3.0f) / kRestCell));
				const int32_t maxX = static_cast<int32_t>(std::floor((std::max({ p0.x, p1.x, p2.x }) + 3.0f) / kRestCell));
				const int32_t minY = static_cast<int32_t>(std::floor((std::min({ p0.y, p1.y, p2.y }) - 3.0f) / kRestCell));
				const int32_t maxY = static_cast<int32_t>(std::floor((std::max({ p0.y, p1.y, p2.y }) + 3.0f) / kRestCell));
				const int32_t minZ = static_cast<int32_t>(std::floor((std::min({ p0.z, p1.z, p2.z }) - 3.0f) / kRestCell));
				const int32_t maxZ = static_cast<int32_t>(std::floor((std::max({ p0.z, p1.z, p2.z }) + 3.0f) / kRestCell));
				for (int32_t gx = minX; gx <= maxX; ++gx)
					for (int32_t gy = minY; gy <= maxY; ++gy)
						for (int32_t gz = minZ; gz <= maxZ; ++gz)
							restGrid[{ gx, gy, gz }].push_back(t);
			}
			std::vector<std::vector<double>> pairSignedSum(cooked.shellCount, std::vector<double>(cooked.shellCount, 0.0));
			std::vector<std::vector<uint32_t>> pairHits(cooked.shellCount, std::vector<uint32_t>(cooked.shellCount, 0u));
			for (uint32_t vi = 0; vi < cooked.renderVertexCount; vi += 2u) {
				if (cooked.renderFreeWeights[vi] <= 0.05f) continue;
				const uint32_t sA = cooked.renderVertShell[vi];
				if (sA >= cooked.shellCount) continue;
				const Nif::float3 p{ cooked.renderVerts[vi].PosBind.x, cooked.renderVerts[vi].PosBind.y, cooked.renderVerts[vi].PosBind.z };
				const int32_t cx = static_cast<int32_t>(std::floor(p.x / kRestCell));
				const int32_t cy = static_cast<int32_t>(std::floor(p.y / kRestCell));
				const int32_t cz = static_cast<int32_t>(std::floor(p.z / kRestCell));
				std::vector<float> bestD2(cooked.shellCount, 36.0f);
				std::vector<float> bestSd(cooked.shellCount, 0.0f);
				for (int32_t dx = -1; dx <= 1; ++dx)
					for (int32_t dy = -1; dy <= 1; ++dy)
						for (int32_t dz = -1; dz <= 1; ++dz) {
							auto git = restGrid.find({ cx + dx, cy + dy, cz + dz });
							if (git == restGrid.end()) continue;
							for (uint32_t t : git->second) {
								const uint32_t sB = restTriShell[t];
								if (sB == sA || sB >= cooked.shellCount) continue;
								const uint32_t i0 = cooked.renderTriangles[t * 3 + 0];
								const uint32_t i1 = cooked.renderTriangles[t * 3 + 1];
								const uint32_t i2 = cooked.renderTriangles[t * 3 + 2];
								float u = 0, v = 0; Nif::float3 cp{};
								const float d2 = ClothOffline::detail::ClosestPointOnTriangle(
									p,
									{ cooked.renderVerts[i0].PosBind.x, cooked.renderVerts[i0].PosBind.y, cooked.renderVerts[i0].PosBind.z },
									{ cooked.renderVerts[i1].PosBind.x, cooked.renderVerts[i1].PosBind.y, cooked.renderVerts[i1].PosBind.z },
									{ cooked.renderVerts[i2].PosBind.x, cooked.renderVerts[i2].PosBind.y, cooked.renderVerts[i2].PosBind.z },
									u, v, cp);
								if (d2 < bestD2[sB]) {
									bestD2[sB] = d2;
									bestSd[sB] = ClothOffline::detail::Dot3(ClothOffline::detail::Sub3(p, cp), restTriOutN[t]);
								}
							}
						}
				for (uint32_t sB = 0; sB < cooked.shellCount; ++sB) {
					if (sB != sA && bestD2[sB] < 36.0f) {
						pairSignedSum[sA][sB] += bestSd[sB];
						pairHits[sA][sB]++;
					}
				}
			}
			for (uint32_t sA = 0; sA < cooked.shellCount; ++sA) {
				for (uint32_t sB = sA + 1; sB < cooked.shellCount; ++sB) {
					const float avgAB = pairHits[sA][sB] > 10 ? static_cast<float>(pairSignedSum[sA][sB] / pairHits[sA][sB]) : 0.0f;
					const float avgBA = pairHits[sB][sA] > 10 ? static_cast<float>(pairSignedSum[sB][sA] / pairHits[sB][sA]) : 0.0f;
					if (avgAB > 0.05f && avgAB > avgBA) {
						outerInnerPairs.push_back({ sA, sB });
						shellIsOuterRole[sA] = 1u;
					} else if (avgBA > 0.05f && avgBA > avgAB) {
						outerInnerPairs.push_back({ sB, sA });
						shellIsOuterRole[sB] = 1u;
					}
				}
			}
		}

		// Create Interactive Win32 Viewport
		ClothUi::InteractiveViewport viewport;
		if (!viewport.Create(L"ClothWorkbench \u2014 Interactive 3D Cloth Diagnostics", 1280, 760, true)) {
			std::cerr << "Failed to create Win32 viewport window\n";
			return 1;
		}

		int activeScenIdx = 0;
		if (!opt.scenarios.empty()) {
			std::string sc0 = ClothOffline::detail::ToLowerCopy(opt.scenarios.front());
			if (sc0 == "spin180") sc0 = "sprint_spin180";
			for (int i = 0; i < 9; ++i) {
				if (sc0 == kViewScenarios[i].id) { activeScenIdx = i; break; }
			}
		}

		OrbitCamera cam{};
		bool paused = false;
		bool stepOnce = false;
		bool showColliders = opt.showColliders;
		bool showBody = true;
		bool waterActive = (opt.waterZ > -1e4f);
		float waterZ = waterActive ? opt.waterZ : 56.0f;
		float wetnessVal = opt.wetnessVal;
		bool windForced = (opt.windSpeedOverride >= 0.0f);
		float windSpeedOverride = opt.windSpeedOverride;
		int manualBlastAge = -1;
		bool saveShotNow = false;
		uint32_t shotCounter = 0;
		const std::filesystem::path exeDir = GetExeDirectory();

		constexpr float kDt = 1.0f / 60.0f;
		const float subDt = kDt / static_cast<float>(opt.substeps);
		const float overfitFrac = std::max(opt.colliderScale - 1.0f, 0.0f) / std::max(opt.colliderScale, 0.01f);
		const float solverFeatureFlags =
			(opt.substeppedInertia ? 1.0f : 0.0f) +
			(opt.antiTunnel ? 2.0f : 0.0f) +
			(opt.trapUnwind ? 4.0f : 0.0f);

		SkeletonPoseState pose;
		ClothDiag::JitterHistoryTracker jitterTracker;
		Nif::Transform prevRoot{};
		Nif::float3 pettiSmoothedHem{};
		bool hasPettiState = false;
		uint32_t simFrame = 0;
		float simTime = 0.0f;
		bool needReset = true;
		bool hasFrameOutput = false;
		bool needDiagRefresh = true;
		bool hasLockedBounds = false;
		Nif::float3 scenBoundsMin{ -32.0f, -32.0f, 0.0f };
		Nif::float3 scenBoundsMax{ 32.0f, 32.0f, 128.0f };

		std::vector<ClothOffline::SimParticleStateGPU> curParticles;
		std::vector<ClothOffline::OutputVertexGPU> curOutput;
		std::vector<Nif::float3> renderPos, renderTargetPos, renderNorm;
		std::vector<uint8_t> renderIsFree;
		ClothOffline::ColliderRigState curColliders{};
		ScenarioEvalResult curEval{};
		Nif::float3 curWindWorld{};
		bool curBlastActive = false;
		bool curBenchActive = false;
		float curBenchZ = -1e5f;

		ClothDiag::ScenarioDiagResult cachedDiag{};
		ClothDiag::SelfCollisionMetrics cachedSelfColDiag{};
		std::vector<float> cachedVertPenDepth(cooked.renderVertexCount, 0.0f);
		std::vector<uint8_t> cachedVertLayerClip(cooked.renderVertexCount, 0u);
		std::vector<Nif::float3> cachedHeatColors = defaultHeatColor;
		std::vector<Nif::float3> cachedCrumpleColors(cooked.renderVertexCount, { 0.12f, 0.15f, 0.24f });
		std::vector<Nif::float3> cachedSelfColColors(cooked.renderVertexCount, { 0.18f, 0.56f, 0.62f });
		std::vector<uint8_t> cachedUvPreviewRgba;
		uint32_t cachedUvPreviewSize = 0;

		double smoothedGpuUs = 0.0;
		double smoothedFps = 60.0;
		auto prevWall = std::chrono::steady_clock::now();

		bool dragOrbit = false, dragPan = false;
		int lastMouseX = 0, lastMouseY = 0;
		int hoverX = -1, hoverY = -1;

		std::vector<UiButtonRect> uiButtons;
		std::vector<ClothUi::ViewportEvent> events;
		uint32_t totalLoopFrames = 0;

		auto triggerScenarioSwitch = [&](int newIdx) {
			activeScenIdx = std::clamp(newIdx, 0, 8);
			windForced = false;
			windSpeedOverride = -1.0f;
			needReset = true;
			hasLockedBounds = false;
		};

		auto executeAction = [&](UiAction act) {
			switch (act) {
			case UiAction::ViewOutfit:  viewMode = ViewMode::Outfit; break;
			case UiAction::ViewShells:  viewMode = ViewMode::Shells; break;
			case UiAction::ViewCrumple: viewMode = ViewMode::Crumple; needDiagRefresh = true; break;
			case UiAction::ViewHeatmap: viewMode = ViewMode::Heatmap; needDiagRefresh = true; break;
			case UiAction::ViewUvDiag:  viewMode = ViewMode::UvDiag; needDiagRefresh = true; break;
			case UiAction::ViewSelfCol: viewMode = ViewMode::SelfCol; needDiagRefresh = true; break;
			case UiAction::Scen0: case UiAction::Scen1: case UiAction::Scen2: case UiAction::Scen3:
			case UiAction::Scen4: case UiAction::Scen5: case UiAction::Scen6: case UiAction::Scen7:
			case UiAction::Scen8:
				triggerScenarioSwitch(static_cast<int>(act) - static_cast<int>(UiAction::Scen0));
				break;
			case UiAction::PlayPause:
				paused = !paused;
				if (paused) needDiagRefresh = true;
				break;
			case UiAction::Step:
				paused = true;
				stepOnce = true;
				needDiagRefresh = true;
				break;
			case UiAction::Reset:
				needReset = true;
				hasLockedBounds = false;
				break;
			case UiAction::ToggleColl:
				showColliders = !showColliders;
				break;
			case UiAction::ToggleBody:
				showBody = !showBody;
				break;
			case UiAction::ToggleWind: {
				const float curMag = std::hypot(curWindWorld.x, curWindWorld.y);
				windForced = true;
				windSpeedOverride = (curMag > 1.0f) ? 0.0f : 320.0f;
				break;
			}
			case UiAction::ToggleWater:
				waterActive = !waterActive;
				if (waterActive && waterZ <= -1e4f) waterZ = 56.0f;
				break;
			case UiAction::CycleWet:
				if (wetnessVal < 0.25f) wetnessVal = 0.5f;
				else if (wetnessVal < 0.7f) wetnessVal = 0.9f;
				else wetnessVal = 0.0f;
				break;
			case UiAction::Blast:
				manualBlastAge = 0;
				break;
			case UiAction::BendDown:
				cookCfg.material.bendCompliance = std::clamp(cookCfg.material.bendCompliance * 0.5f, 1e-6f, 5e-3f);
				break;
			case UiAction::BendUp:
				cookCfg.material.bendCompliance = std::clamp(cookCfg.material.bendCompliance * 2.0f, 1e-6f, 5e-3f);
				break;
			case UiAction::PettiDown:
				cookCfg.material.petticoatStrength = std::clamp(std::round((cookCfg.material.petticoatStrength - 0.10f) * 100.0f) / 100.0f, 0.0f, 1.0f);
				break;
			case UiAction::PettiUp:
				cookCfg.material.petticoatStrength = std::clamp(std::round((cookCfg.material.petticoatStrength + 0.10f) * 100.0f) / 100.0f, 0.0f, 1.0f);
				break;
			case UiAction::CycleSelfCol:
				selfColMode = (selfColMode + 1u) % 3u;
				needDiagRefresh = true;
				break;
			case UiAction::SelfColThickDown:
				selfColThickness = std::clamp(std::round((selfColThickness - 0.15f) * 100.0f) / 100.0f, 0.15f, 3.0f);
				needDiagRefresh = true;
				break;
			case UiAction::SelfColThickUp:
				selfColThickness = std::clamp(std::round((selfColThickness + 0.15f) * 100.0f) / 100.0f, 0.15f, 3.0f);
				needDiagRefresh = true;
				break;
			case UiAction::Shot:
				saveShotNow = true;
				break;
			default:
				break;
			}
		};

		while (viewport.IsOpen()) {
			viewport.PumpEvents(events);
			if (!viewport.IsOpen()) break;

			const uint32_t winW = viewport.Width();
			const uint32_t winH = viewport.Height();

			// Build button hit boxes matching current window dimensions before dispatching events
			const bool effWindActive = (std::hypot(curWindWorld.x, curWindWorld.y) > 1.0f) || (windForced && windSpeedOverride > 1.0f);
			uiButtons = BuildViewToolbars(winW, winH, viewMode, activeScenIdx, paused, showColliders, showBody,
				effWindActive, waterActive, wetnessVal, curBlastActive || manualBlastAge >= 0, selfColMode);

			for (const auto& ev : events) {
				if (ev.type == ClothUi::ViewportEvent::Type::MouseDown) {
					hoverX = ev.x; hoverY = ev.y;
					if (ev.button == 0) {
						bool consumedByUi = false;
						if (ev.y < kViewTopBarH || ev.y >= static_cast<int>(winH) - kViewBotBarH) {
							for (const auto& b : uiButtons) {
								if (ev.x >= b.x0 && ev.x < b.x1 && ev.y >= b.y0 && ev.y < b.y1) {
									executeAction(b.action);
									consumedByUi = true;
									break;
								}
							}
							consumedByUi = true;  // never start camera orbit inside toolbar strip
						}
						if (!consumedByUi) {
							dragOrbit = true;
							lastMouseX = ev.x;
							lastMouseY = ev.y;
						}
					} else if (ev.button == 1 || ev.button == 2) {
						dragPan = true;
						lastMouseX = ev.x;
						lastMouseY = ev.y;
					}
				} else if (ev.type == ClothUi::ViewportEvent::Type::MouseUp) {
					if (ev.button == 0) dragOrbit = false;
					if (ev.button == 1 || ev.button == 2) dragPan = false;
				} else if (ev.type == ClothUi::ViewportEvent::Type::MouseMove) {
					hoverX = ev.x; hoverY = ev.y;
					const int dx = ev.x - lastMouseX;
					const int dy = ev.y - lastMouseY;
					lastMouseX = ev.x;
					lastMouseY = ev.y;
					if (dragOrbit) {
						cam.yawDeg += static_cast<float>(dx) * 0.45f;
						cam.pitchDeg = std::clamp(cam.pitchDeg + static_cast<float>(dy) * 0.45f, -75.0f, 75.0f);
					}
					if (dragPan) {
						const int panelW = (viewMode == ViewMode::UvDiag) ? static_cast<int>(winW / 2u) : static_cast<int>(winW);
						const int panelH = std::max(32, static_cast<int>(winH) - kViewTopBarH - kViewBotBarH);
						const float maxSpan = std::max({
							scenBoundsMax.x - scenBoundsMin.x,
							scenBoundsMax.y - scenBoundsMin.y,
							scenBoundsMax.z - scenBoundsMin.z,
							10.0f });
						const float scale = (0.86f * static_cast<float>(std::min(panelW, panelH)) / maxSpan) * std::clamp(cam.zoom, 0.4f, 3.0f);
						const float invScale = 1.0f / std::max(scale, 1e-3f);
						cam.panX += static_cast<float>(dx) * invScale;
						cam.panY -= static_cast<float>(dy) * invScale;
					}
				} else if (ev.type == ClothUi::ViewportEvent::Type::MouseWheel) {
					const float factor = std::pow(1.12f, static_cast<float>(ev.delta) / 120.0f);
					cam.zoom = std::clamp(cam.zoom * factor, 0.4f, 3.0f);
				} else if (ev.type == ClothUi::ViewportEvent::Type::KeyDown) {
					if (ev.vk == VK_ESCAPE) {
						viewport.Close();
						break;
					} else if (ev.vk == VK_SPACE) {
						executeAction(UiAction::PlayPause);
					} else if (ev.vk == VK_BACK) {
						executeAction(UiAction::Reset);
					}
				} else if (ev.type == ClothUi::ViewportEvent::Type::Char) {
					const char ch = ev.ch;
					if (ch >= '1' && ch <= '9') {
						triggerScenarioSwitch(ch - '1');
					} else if (ch == '.') {
						executeAction(UiAction::Step);
					} else if (ch == 'r' || ch == 'R') {
						cam.Reset();
					} else if (ch == 'v' || ch == 'V') {
						viewMode = static_cast<ViewMode>((static_cast<int>(viewMode) + 1) % 6);
						needDiagRefresh = true;
					} else if (ch == 'c' || ch == 'C') {
						executeAction(UiAction::ToggleColl);
					} else if (ch == 'b' || ch == 'B') {
						executeAction(UiAction::ToggleBody);
					} else if (ch == 'w' || ch == 'W') {
						executeAction(UiAction::ToggleWind);
					} else if (ch == 't' || ch == 'T') {
						executeAction(UiAction::ToggleWater);
					} else if (ch == 'u' || ch == 'U') {
						executeAction(UiAction::CycleWet);
					} else if (ch == 'f' || ch == 'F') {
						executeAction(UiAction::Blast);
					} else if (ch == '[') {
						executeAction(UiAction::BendDown);
					} else if (ch == ']') {
						executeAction(UiAction::BendUp);
					} else if (ch == '-') {
						executeAction(UiAction::PettiDown);
					} else if (ch == '+' || ch == '=') {
						executeAction(UiAction::PettiUp);
					} else if (ch == 's' || ch == 'S') {
						executeAction(UiAction::Shot);
					}
				}
			}
			if (!viewport.IsOpen()) break;

			const std::string scenId = kViewScenarios[activeScenIdx].id;
			const bool shouldStep = !hasFrameOutput || !paused || stepOnce || needReset;
			stepOnce = false;

			if (shouldStep) {
				if (scenId == "showcase" && simFrame >= 210u && !needReset) {
					needReset = true;
				}
				const bool resetSim = needReset;
				if (resetSim) {
					pose.Init(skelNif);
					jitterTracker.Reset(cooked.simParticles, kDt);
					prevRoot = Nif::Transform{};
					hasPettiState = false;
					simFrame = 0;
					simTime = 0.0f;
					needReset = false;
					needDiagRefresh = true;
					if (scenId == "showcase" || scenId == "sit" || scenId == "crouch") {
						scenBoundsMin = { -32.0f, -32.0f, 0.0f };
						scenBoundsMax = { 32.0f, 32.0f, 128.0f };
						hasLockedBounds = true;
					} else {
						hasLockedBounds = false;
					}
				} else {
					++simFrame;
				}

				const float prevSimTime = simTime;
				if (!resetSim) simTime += kDt;

				pose.EvaluateScenario(scenId, simFrame, kDt, curEval);

				Nif::float3 windWorld = curEval.windWorld;
				float windGust = curEval.windGust;
				if (windForced) {
					const float ang = windDirRotating ? (simTime * 0.6f) : (windDirDeg * 3.14159265f / 180.0f);
					windWorld = { std::cos(ang) * windSpeedOverride, std::sin(ang) * windSpeedOverride, 0.0f };
					windGust = (windSpeedOverride > 1.0f) ? opt.windGustOverride : 0.0f;
				} else if (opt.windGustExplicit && std::hypot(windWorld.x, windWorld.y) > 0.1f) {
					windGust = opt.windGustOverride;
				}
				curWindWorld = windWorld;

				const Nif::Transform curRoot = curEval.rootWorld;
				const Nif::Transform invRoot = curRoot.Invert();
				Nif::Transform deltaRoot{};
				if (!resetSim) deltaRoot = invRoot * prevRoot;
				prevRoot = curRoot;

				Nif::Transform pelvisDelta{};
				{
					auto bit = pose.bindActorLocal.find("npc pelvis [pelv]");
					auto cit = pose.curActorLocal.find("npc pelvis [pelv]");
					if (bit != pose.bindActorLocal.end() && cit != pose.curActorLocal.end()) {
						pelvisDelta = cit->second * bit->second.Invert();
					}
				}

				std::vector<Nif::float4> boneMatrices(static_cast<size_t>(boneCount) * 3u);
				for (size_t b = 0; b < shape->bones.size(); ++b) {
					const auto& lname = shapeBoneLower[b];
					Nif::Transform animLocal = shapeBoneInvS2B[b];
					auto cit = pose.curActorLocal.find(lname);
					auto bit = pose.bindActorLocal.find(lname);
					if (cit != pose.curActorLocal.end() && bit != pose.bindActorLocal.end()) {
						const Nif::Transform deltaFromBind = cit->second * bit->second.Invert();
						animLocal = deltaFromBind * shapeBoneInvS2B[b];
					} else {
						animLocal = pelvisDelta * shapeBoneInvS2B[b];
					}
					const Nif::Transform boneMat = animLocal * shape->bones[b].skinToBone;
					PackTransform3x4(boneMat, &boneMatrices[b * 3u]);
				}
				if (shape->bones.empty()) {
					PackTransform3x4(Nif::Transform{}, &boneMatrices[0]);
				}

				{
					D3D11_MAPPED_SUBRESOURCE mapped{};
					if (SUCCEEDED(ctx->Map(curBonesBuf.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
						std::memcpy(mapped.pData, boneMatrices.data(), boneMatrices.size() * sizeof(Nif::float4));
						ctx->Unmap(curBonesBuf.Get(), 0);
					}
				}

				curColliders = ClothOffline::ColliderRigState{};
				if (rigDef) {
					ClothOffline::EvaluateColliderRigOffline(*rigDef, pose.curActorLocal, opt.colliderScale, curColliders);
				}

				const auto& mat = cookCfg.material;
				float gravityMult = mat.gravityScale;
				float dampingVal = mat.damping;
				float windMult = mat.windScale;
				float bendComp = mat.bendCompliance;
				float frictionVal = mat.friction;
				if (wetnessVal > 0.001f) {
					const float w = std::clamp(wetnessVal, 0.0f, 1.0f);
					gravityMult *= (1.0f + 0.45f * w);
					dampingVal += 1.25f * w;
					windMult *= (1.0f - 0.55f * w);
					bendComp *= (1.0f + 0.85f * w);
					frictionVal = std::clamp(frictionVal + 0.25f * w, 0.0f, 0.95f);
				}

				const Nif::float3 gravLocal = invRoot.RotateVector({ 0.0f, 0.0f, -ClothOffline::kSkyrimGravityUnits * gravityMult });
				const Nif::float3 windLocal = invRoot.RotateVector({
					windWorld.x * windMult,
					windWorld.y * windMult,
					windWorld.z * windMult
				});

				ClothOffline::SimFrameCB fd{};
				PackTransform3x4(deltaRoot, fd.DeltaRootLocal);
				fd.GravityLocal = { gravLocal.x, gravLocal.y, gravLocal.z, dampingVal };
				fd.WindLocal = { windLocal.x, windLocal.y, windLocal.z, windGust };
				fd.SolverParams0 = { kDt, subDt, mat.inertiaScale, ClothOffline::kMaxInertiaStepUnits };
				fd.SolverParams1 = { mat.dragCoeff, mat.liftCoeff, mat.animDrive, ClothOffline::kMaxClothSpeedUnits };
				fd.CollideParams = { mat.maxDistScale, mat.backstopStrength, opt.margin, frictionVal };
				fd.FloorAndTime = { curColliders.floorLocalZ, simTime, prevSimTime, mat.tetherSlack };
				fd.Counts[0] = cooked.activeSimCount;
				fd.Counts[1] = cooked.renderVertexCount;
				fd.Counts[2] = boneCount;
				fd.Counts[3] = curColliders.capsuleCount;
				fd.Flags[0] = resetSim ? 1u : 0u;
				fd.Flags[1] = 0u;
				fd.Flags[2] = 0u;
				fd.Flags[3] = 1u;
				fd.FusedParams = { mat.stretchCompliance, bendComp, opt.seamFade, overfitFrac };
				fd.BatchCounts[0] = static_cast<uint32_t>(cooked.stretchBatches.size());
				fd.BatchCounts[1] = static_cast<uint32_t>(cooked.bendBatches.size());
				fd.BatchCounts[2] = cooked.activeRenderVertexCount;
				fd.BatchCounts[3] = opt.substeps;
				fd.BoneSlice[0] = 0u;
				fd.BoneSlice[1] = 0u;
				fd.BoneSlice[2] = curColliders.capsuleCount;
				fd.BoneSlice[3] = 0u;
				if (curColliders.capsuleCount > 0)
					std::memcpy(fd.Capsules, curColliders.capsules.data(), curColliders.capsuleCount * sizeof(ClothOffline::TaperedCapsuleGPU));

				fd.WaterParams = waterActive
					? Nif::float4{ waterZ, 520.0f, 6.5f, 1.0f }
					: Nif::float4{ -1e5f, 0.0f, 0.0f, 0.0f };

				uint32_t envPlaneCount = 0;
				curBenchActive = false;
				curBenchZ = -1e5f;
				if (opt.seatZ > -1e4f) {
					fd.EnvPlanes[envPlaneCount++] = { 0.0f, 0.0f, 1.0f, opt.seatZ };
					curBenchActive = true;
					curBenchZ = opt.seatZ;
				} else if (curEval.hasAutoSeatPlane) {
					fd.EnvPlanes[envPlaneCount++] = { 0.0f, 0.0f, 1.0f, curEval.autoSeatPlaneZ };
					curBenchActive = true;
					curBenchZ = curEval.autoSeatPlaneZ;
				}
				if (opt.wallY > -1e4f && envPlaneCount < ClothOffline::kMaxEnvPlanes) {
					fd.EnvPlanes[envPlaneCount++] = { 0.0f, 1.0f, 0.0f, opt.wallY };
				}
				fd.BoneSlice[1] = envPlaneCount;

				curBlastActive = false;
				int activeBlastAge = 0;
				float activeBlastStr = 0.0f;
				Nif::float3 activeBlastDir{ 0.0f, 0.0f, 0.0f };
				if (manualBlastAge >= 0 && manualBlastAge < 15) {
					curBlastActive = true;
					activeBlastAge = manualBlastAge;
					activeBlastStr = opt.blastStrength;
					activeBlastDir = opt.blastDir;
					++manualBlastAge;
					if (manualBlastAge >= 15) manualBlastAge = -1;
				} else if (opt.blastFrame >= 0 && static_cast<int>(simFrame) >= opt.blastFrame && static_cast<int>(simFrame) < opt.blastFrame + 15) {
					curBlastActive = true;
					activeBlastAge = static_cast<int>(simFrame) - opt.blastFrame;
					activeBlastStr = opt.blastStrength;
					activeBlastDir = opt.blastDir;
				} else if (curEval.hasAutoBlast) {
					curBlastActive = true;
					activeBlastAge = curEval.autoBlastAge;
					activeBlastStr = curEval.autoBlastStrength;
					activeBlastDir = curEval.autoBlastDir;
				}
				if (curBlastActive) {
					const float decay = std::clamp(1.0f - static_cast<float>(activeBlastAge) / 15.0f, 0.0f, 1.0f);
					const float effStr = activeBlastStr * decay * decay;
					const float dLen = std::sqrt(ClothOffline::detail::LenSq3(activeBlastDir));
					Nif::float3 unitDir{ 0.0f, 0.0f, 0.0f };
					if (dLen > 1e-3f) {
						unitDir = { activeBlastDir.x / dLen, activeBlastDir.y / dLen, activeBlastDir.z / dLen };
					}
					Nif::float3 originLocal = (curColliders.bodyCenterLocal.w > 0.5f)
						? Nif::float3{ curColliders.bodyCenterLocal.x, curColliders.bodyCenterLocal.y, curColliders.bodyCenterLocal.z }
						: Nif::float3{ 0.0f, 0.0f, 70.0f };
					if (dLen > 0.25f) {
						originLocal.x -= unitDir.x * 35.0f;
						originLocal.y -= unitDir.y * 35.0f;
						originLocal.z -= unitDir.z * 15.0f;
					}
					fd.ClothForcePosRadius[0] = { originLocal.x, originLocal.y, originLocal.z, 300.0f };
					fd.ClothForceDirStrength[0] = { unitDir.x, unitDir.y, unitDir.z, effStr };
					fd.BoneSlice[3] = 1u;
				}

				fd.ClothPetticoatParams = {
					0.0f,
					solverFeatureFlags,
					cooked.signedLayerConstraintCount > 0 ? 1.0f : 0.0f,
					static_cast<float>(curColliders.bodyCoreCapsuleCount)
				};
				fd.ClothBodyCenter = curColliders.bodyCenterLocal;

				if (mat.petticoatStrength > 0.001f && cooked.petticoat.valid) {
					auto getLoc = [&](const char* nm, Nif::float3 fb) -> Nif::float3 {
						auto it = pose.curActorLocal.find(ClothOffline::detail::ToLowerCopy(nm));
						return it != pose.curActorLocal.end() ? it->second.translate : fb;
					};
					const Nif::float3 pelvisLocal = getLoc("NPC Pelvis [Pelv]", { 0.0f, 0.0f, 70.0f });
					const Nif::float3 lCalf = getLoc("NPC L Calf [LClf]", pelvisLocal);
					const Nif::float3 rCalf = getLoc("NPC R Calf [RClf]", pelvisLocal);
					const Nif::float3 kneeMid = ClothOffline::detail::Scale3(ClothOffline::detail::Add3(lCalf, rCalf), 0.5f);
					const float strideXY = std::hypot(lCalf.x - rCalf.x, lCalf.y - rCalf.y);
					const float hemZ = std::max(pelvisLocal.z + cooked.petticoat.zOffsetHem, curColliders.floorLocalZ + 4.0f);
					const Nif::float3 targetHem{
						pelvisLocal.x + (kneeMid.x - pelvisLocal.x) * 0.70f,
						pelvisLocal.y + (kneeMid.y - pelvisLocal.y) * 0.70f,
						hemZ
					};
					if (resetSim || !hasPettiState) {
						pettiSmoothedHem = targetHem;
						hasPettiState = true;
					} else {
						const float alpha = std::clamp(1.0f - std::exp(-10.0f * kDt), 0.0f, 1.0f);
						pettiSmoothedHem.x += (targetHem.x - pettiSmoothedHem.x) * alpha;
						pettiSmoothedHem.y += (targetHem.y - pettiSmoothedHem.y) * alpha;
						pettiSmoothedHem.z += (targetHem.z - pettiSmoothedHem.z) * alpha;
					}
					float effStiff = std::clamp(mat.petticoatStrength, 0.0f, 1.0f);
					float effFull = std::clamp(mat.petticoatFullness, 0.5f, 1.5f);
					if (curEval.sittingOrSneaking) {
						effStiff *= 0.30f;
						effFull *= 0.78f;
					}
					const float stridePad = 0.20f * std::max(0.0f, strideXY - 12.0f);
					const Nif::float3 pTop{ pelvisLocal.x, pelvisLocal.y, pelvisLocal.z + cooked.petticoat.zOffsetTop };
					const Nif::float3 pHem = pettiSmoothedHem;
					const Nif::float3 pMid = ClothOffline::detail::Scale3(ClothOffline::detail::Add3(pTop, pHem), 0.5f);
					const float rTop = std::max(cooked.petticoat.radiusTop * effFull, 3.0f);
					const float rMid = std::max((cooked.petticoat.radiusMid + stridePad * 0.5f) * effFull, 3.5f);
					const float rHem = std::max((cooked.petticoat.radiusHem + stridePad) * effFull, 4.0f);
					fd.ClothPetticoatCapsules[0].P0Radius0 = { pTop.x, pTop.y, pTop.z, rTop };
					fd.ClothPetticoatCapsules[0].P1Radius1 = { pMid.x, pMid.y, pMid.z, rMid };
					fd.ClothPetticoatCapsules[1].P0Radius0 = { pMid.x, pMid.y, pMid.z, rMid };
					fd.ClothPetticoatCapsules[1].P1Radius1 = { pHem.x, pHem.y, pHem.z, rHem };
					fd.ClothPetticoatParams.x = effStiff;
				}
				const uint32_t effScStride = (opt.selfColStride > 0u) ? opt.selfColStride : ((selfColMode == 1u) ? 2u : 1u);
				fd.ClothSelfColParams = { selfColThickness, opt.selfColFriction, opt.selfColStiffness, cooked.selfColCellSize };
				fd.ClothSelfColCounts[0] = selfColMode;
				fd.ClothSelfColCounts[1] = static_cast<uint32_t>(cooked.clothTriangles.size());
				fd.ClothSelfColCounts[2] = effScStride;
				fd.ClothSelfColCounts[3] = 0u;

				{
					D3D11_MAPPED_SUBRESOURCE mapped{};
					if (SUCCEEDED(ctx->Map(cbBuf.Get(), 0, D3D11_MAP_WRITE_DISCARD, 0, &mapped))) {
						std::memcpy(mapped.pData, &fd, sizeof(fd));
						ctx->Unmap(cbBuf.Get(), 0);
					}
				}

				ID3D11Buffer* cbs[1] = { cbBuf.Get() };
				ctx->CSSetConstantBuffers(0, 1, cbs);
				ID3D11UnorderedAccessView* nullUav[1] = { nullptr };
				ID3D11ShaderResourceView* nullSrvs[9] = {};

				ctx->Begin(qDisjoint.Get());
				ctx->End(qStart.Get());

				{
					ID3D11ShaderResourceView* srvs[9] = {
						simRestSrv.Get(), curBonesSrv.Get(), stretchSrv.Get(), bendSrv.Get(),
						stretchBatchSrv.Get(), bendBatchSrv.Get(), signedLayerSrv.Get(),
						triSrv.Get(), selfColDataSrv.Get()
					};
					ID3D11UnorderedAccessView* uavs[1] = { particleUav.Get() };
					ctx->CSSetShader(fusedCS.Get(), nullptr, 0);
					ctx->CSSetShaderResources(0, 9, srvs);
					ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
					ctx->Dispatch(1, 1, 1);
					ctx->CSSetUnorderedAccessViews(0, 1, nullUav, nullptr);
					ctx->CSSetShaderResources(0, 9, nullSrvs);
				}
				if (!resetSim && selfColMode == 2u && !cooked.clothTriangles.empty()) {
					const uint32_t groups = (cooked.activeSimCount + 63u) / 64u;
					for (uint32_t scIter = 0u; scIter < 2u; ++scIter) {
						ID3D11ShaderResourceView* scSrvs[4] = {
							particleSrv.Get(), simRestSrv.Get(), triSrv.Get(), selfColDataSrv.Get()
						};
						ID3D11UnorderedAccessView* scratchUav[1] = { selfColScratchUav.Get() };
						ctx->CSSetShader(selfColTriCS.Get(), nullptr, 0);
						ctx->CSSetShaderResources(0, 4, scSrvs);
						ctx->CSSetUnorderedAccessViews(0, 1, scratchUav, nullptr);
						ctx->Dispatch(groups, 1, 1);
						ctx->CSSetUnorderedAccessViews(0, 1, nullUav, nullptr);
						ctx->CSSetShaderResources(0, 4, nullSrvs);

						ID3D11ShaderResourceView* apSrvs[1] = { selfColScratchSrv.Get() };
						ID3D11UnorderedAccessView* pUav[1] = { particleUav.Get() };
						ctx->CSSetShader(selfColApplyCS.Get(), nullptr, 0);
						ctx->CSSetShaderResources(0, 1, apSrvs);
						ctx->CSSetUnorderedAccessViews(0, 1, pUav, nullptr);
						ctx->Dispatch(groups, 1, 1);
						ctx->CSSetUnorderedAccessViews(0, 1, nullUav, nullptr);
						ctx->CSSetShaderResources(0, 1, nullSrvs);
					}
				}
				if (cooked.usedProxyMesh) {
					ID3D11ShaderResourceView* srvs[4] = {
						simRestSrv.Get(), particleSrv.Get(), triSrv.Get(), proxyAdjSrv.Get()
					};
					ID3D11UnorderedAccessView* uavs[1] = { proxyFrameUav.Get() };
					ctx->CSSetShader(proxyNormalsCS.Get(), nullptr, 0);
					ctx->CSSetShaderResources(0, 4, srvs);
					ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
					ctx->Dispatch((cooked.activeSimCount + 63u) / 64u, 1, 1);
					ctx->CSSetUnorderedAccessViews(0, 1, nullUav, nullptr);
					ctx->CSSetShaderResources(0, 4, nullSrvs);
				}
				if (cooked.activeRenderVertexCount > 0) {
					ID3D11ShaderResourceView* srvs[8] = {
						renderRestSrv.Get(), particleSrv.Get(), triSrv.Get(), renderAdjSrv.Get(),
						curBonesSrv.Get(), activeRenderIdxSrv.Get(), simRestSrv.Get(), proxyFrameSrv.Get()
					};
					ID3D11UnorderedAccessView* uavs[1] = { outputUav.Get() };
					ctx->CSSetShader(finalizeCS.Get(), nullptr, 0);
					ctx->CSSetShaderResources(0, 8, srvs);
					ctx->CSSetUnorderedAccessViews(0, 1, uavs, nullptr);
					ctx->Dispatch((cooked.activeRenderVertexCount + 63u) / 64u, 1, 1);
					ctx->CSSetUnorderedAccessViews(0, 1, nullUav, nullptr);
					ctx->CSSetShaderResources(0, 8, nullSrvs);
				}

				ctx->End(qEnd.Get());
				ctx->End(qDisjoint.Get());

				if (!resetSim) {
					D3D11_QUERY_DATA_TIMESTAMP_DISJOINT disj{};
					UINT64 t0 = 0, t1 = 0;
					while (ctx->GetData(qDisjoint.Get(), &disj, sizeof(disj), 0) == S_FALSE) {}
					while (ctx->GetData(qStart.Get(), &t0, sizeof(t0), 0) == S_FALSE) {}
					while (ctx->GetData(qEnd.Get(), &t1, sizeof(t1), 0) == S_FALSE) {}
					if (!disj.Disjoint && disj.Frequency > 0 && t1 >= t0) {
						const double gpuUs = (static_cast<double>(t1 - t0) * 1e6) / static_cast<double>(disj.Frequency);
						smoothedGpuUs = (smoothedGpuUs <= 0.0) ? gpuUs : (0.85 * smoothedGpuUs + 0.15 * gpuUs);
					}
				}

				ReadbackBuffer(device.Get(), ctx.Get(), particleBuf.Get(), cooked.activeSimCount, curParticles);
				ReadbackBuffer(device.Get(), ctx.Get(), outputBuf.Get(), cooked.renderVertexCount, curOutput);
				jitterTracker.PushFrame(curParticles);

				uint32_t nanCount = 0;
				DecodeClothOutput(cooked, curOutput, boneMatrices, boneCount, renderPos, renderTargetPos, renderNorm, renderIsFree, nanCount);
				for (auto& em : extraMeshes) {
					EvaluateSkinnedExtraMesh(em, pose, pelvisDelta);
				}

				if (!hasLockedBounds) {
					Nif::float3 bMin{ FLT_MAX, FLT_MAX, FLT_MAX }, bMax{ -FLT_MAX, -FLT_MAX, -FLT_MAX };
					auto expandPts = [&](const std::vector<Nif::float3>& pts) {
						for (const auto& p : pts) {
							bMin.x = std::min(bMin.x, p.x); bMin.y = std::min(bMin.y, p.y); bMin.z = std::min(bMin.z, p.z);
							bMax.x = std::max(bMax.x, p.x); bMax.y = std::max(bMax.y, p.y); bMax.z = std::max(bMax.z, p.z);
						}
					};
					expandPts(renderPos);
					for (const auto& em : extraMeshes) expandPts(em.curPos);
					scenBoundsMin = { bMin.x - 8.0f, bMin.y - 8.0f, std::min(bMin.z - 4.0f, 0.0f) };
					scenBoundsMax = { bMax.x + 8.0f, bMax.y + 8.0f, bMax.z + 6.0f };
					hasLockedBounds = true;
				}

				hasFrameOutput = true;
				if (simFrame == 0u || (simFrame % 6u == 0u) || paused) {
					needDiagRefresh = true;
				}
			}

			const int viewPortH = std::max(64, static_cast<int>(winH) - kViewTopBarH - kViewBotBarH);
			const int rightW = static_cast<int>(winW) - static_cast<int>(winW / 2u) - 1;
			uint32_t desiredUvSide = static_cast<uint32_t>(std::clamp(std::min(rightW - 16, viewPortH - 16), 128, 1024));
			desiredUvSide &= ~1u;

			if (hasFrameOutput && (needDiagRefresh || (viewMode == ViewMode::UvDiag && cachedUvPreviewSize != desiredUvSide))) {
				cachedDiag = ClothDiag::EvaluateScenarioDiagnostics(
					cooked, cookCfg, precompDiag, jitterTracker, curColliders,
					outerInnerPairs, shellIsOuterRole, curParticles,
					renderPos, renderTargetPos, renderIsFree,
					cachedVertPenDepth, cachedVertLayerClip);
				cachedSelfColDiag = ClothDiag::ComputeSelfCollisionMetrics(cooked, curParticles, selfColThickness);

				cachedHeatColors.resize(cooked.renderVertexCount);
				cachedCrumpleColors.resize(cooked.renderVertexCount);
				cachedSelfColColors.resize(cooked.renderVertexCount);
				for (uint32_t vi = 0; vi < cooked.renderVertexCount; ++vi) {
					if (cachedVertPenDepth[vi] > 0.0f) {
						cachedHeatColors[vi] = { 1.0f, 0.08f, 0.72f };
					} else if (cachedVertLayerClip[vi]) {
						cachedHeatColors[vi] = { 1.0f, 0.55f, 0.05f };
					} else {
						cachedHeatColors[vi] = defaultHeatColor[vi];
					}
					cachedCrumpleColors[vi] = renderIsFree[vi] ? CrumpleColor(cachedDiag.vertCrumple[vi]) : Nif::float3{ 0.12f, 0.15f, 0.24f };
					float scMask = 0.0f, scHit = 0.0f;
					const auto& rv = cooked.renderVerts[vi];
					if (cooked.usedProxyMesh && rv.ProxyBary.w > 0.5f && rv.ActiveSimIdx < cooked.clothTriangles.size()) {
						const auto& tr = cooked.clothTriangles[rv.ActiveSimIdx];
						const float u = rv.ProxyBary.x, v = rv.ProxyBary.y, w = 1.0f - u - v;
						if (tr.V0 < cooked.selfColData.size() && tr.V1 < cooked.selfColData.size() && tr.V2 < cooked.selfColData.size()) {
							scMask = w * cooked.selfColData[tr.V0].x + u * cooked.selfColData[tr.V1].x + v * cooked.selfColData[tr.V2].x;
						}
						if (tr.V0 < cachedSelfColDiag.perSimIntersectHit.size() && tr.V1 < cachedSelfColDiag.perSimIntersectHit.size() && tr.V2 < cachedSelfColDiag.perSimIntersectHit.size()) {
							scHit = std::max({ cachedSelfColDiag.perSimIntersectHit[tr.V0], cachedSelfColDiag.perSimIntersectHit[tr.V1], cachedSelfColDiag.perSimIntersectHit[tr.V2] });
						}
					} else if (!cooked.usedProxyMesh && rv.ActiveSimIdx < cooked.selfColData.size()) {
						scMask = cooked.selfColData[rv.ActiveSimIdx].x;
						if (rv.ActiveSimIdx < cachedSelfColDiag.perSimIntersectHit.size())
							scHit = cachedSelfColDiag.perSimIntersectHit[rv.ActiveSimIdx];
					}
					if (scHit > 0.5f) {
						cachedSelfColColors[vi] = { 1.0f, 0.16f, 0.12f };  // bright red = live self-intersection
					} else if (scMask > 0.05f) {
						cachedSelfColColors[vi] = { 0.12f, 0.45f + 0.45f * scMask, 0.55f + 0.40f * scMask };  // teal = active self-col mask
					} else {
						cachedSelfColColors[vi] = { 0.14f, 0.16f, 0.22f };  // dark slate = excluded
					}
				}

				if (viewMode == ViewMode::UvDiag) {
					std::vector<float> vertBodyPenNorm(cooked.renderVertexCount, 0.0f);
					std::vector<float> vertJitterNorm(cooked.renderVertexCount, 0.0f);
					for (uint32_t vi = 0; vi < cooked.renderVertexCount; ++vi) {
						vertBodyPenNorm[vi] = std::clamp(cachedVertPenDepth[vi] / 1.5f, 0.0f, 1.0f);
						const auto& rv = cooked.renderVerts[vi];
						if (!renderIsFree[vi]) continue;
						if (cooked.usedProxyMesh && rv.ProxyBary.w > 0.5f && rv.ActiveSimIdx < cooked.clothTriangles.size()) {
							const auto& tr = cooked.clothTriangles[rv.ActiveSimIdx];
							const float u = rv.ProxyBary.x, v = rv.ProxyBary.y, w = 1.0f - u - v;
							const float j0 = (tr.V0 < cachedDiag.jitter.perSimJitterNorm.size()) ? cachedDiag.jitter.perSimJitterNorm[tr.V0] : 0.0f;
							const float j1 = (tr.V1 < cachedDiag.jitter.perSimJitterNorm.size()) ? cachedDiag.jitter.perSimJitterNorm[tr.V1] : 0.0f;
							const float j2 = (tr.V2 < cachedDiag.jitter.perSimJitterNorm.size()) ? cachedDiag.jitter.perSimJitterNorm[tr.V2] : 0.0f;
							vertJitterNorm[vi] = std::clamp(w * j0 + u * j1 + v * j2, 0.0f, 1.0f);
						} else if (!cooked.usedProxyMesh && rv.ActiveSimIdx < cachedDiag.jitter.perSimJitterNorm.size()) {
							vertJitterNorm[vi] = cachedDiag.jitter.perSimJitterNorm[rv.ActiveSimIdx];
						}
					}
					std::vector<uint8_t> dummyUvRgba;
					ClothDiag::RenderDiagUvAtlas(
						desiredUvSide, cooked.renderUVs, cooked.renderTriangles,
						vertBodyPenNorm, cachedVertLayerClip, cachedDiag.vertCrumple, vertJitterNorm,
						dummyUvRgba, cachedUvPreviewRgba);

					const int uvScale = (desiredUvSide >= 512u) ? 2 : 1;
					const int half = static_cast<int>(desiredUvSide / 2u);
					const int inset = (uvScale == 2) ? 10 : 6;
					StampTextOnRgba(cachedUvPreviewRgba, desiredUvSide, desiredUvSide, inset, inset, "BODYPEN", uvScale, 255, 110, 110);
					StampTextOnRgba(cachedUvPreviewRgba, desiredUvSide, desiredUvSide, half + inset, inset, "LAYERCLIP", uvScale, 255, 180, 90);
					StampTextOnRgba(cachedUvPreviewRgba, desiredUvSide, desiredUvSide, inset, half + inset, "CRUMPLE", uvScale, 120, 235, 255);
					StampTextOnRgba(cachedUvPreviewRgba, desiredUvSide, desiredUvSide, half + inset, half + inset, "JITTER", uvScale, 255, 240, 100);
					cachedUvPreviewSize = desiredUvSide;
				}
				needDiagRefresh = false;
			} else if (hasFrameOutput && shouldStep && (viewMode == ViewMode::Crumple || viewMode == ViewMode::UvDiag)) {
				const auto vc = ClothDiag::ComputeFrameVertCrumple(cooked, precompDiag, renderPos, renderTargetPos, renderIsFree, &curParticles);
				for (uint32_t vi = 0; vi < cooked.renderVertexCount; ++vi) {
					cachedCrumpleColors[vi] = renderIsFree[vi] ? CrumpleColor(vc[vi]) : Nif::float3{ 0.12f, 0.15f, 0.24f };
				}
			}

			// Render viewport canvas
			Canvas canvas(winW, winH, 18, 20, 26);
			if (hasFrameOutput) {
				std::vector<Nif::float3> dispPos, dispNorm;
				std::vector<SkinnedExtraMesh> dispExtras;
				ClothOffline::ColliderRigState dispColliders{};
				const bool useDispYaw = (std::abs(curEval.rootYawRad) > 1e-4f);
				if (useDispYaw) {
					const Nif::float3 piv{ curColliders.bodyCenterLocal.x, curColliders.bodyCenterLocal.y, curColliders.bodyCenterLocal.z };
					ApplyDisplayYawToScene(curEval.rootYawRad, piv, renderPos, renderNorm, extraMeshes, curColliders,
						dispPos, dispNorm, dispExtras, dispColliders);
				}

				std::vector<RenderMeshItem> items;
				items.reserve(extraMeshes.size() + 1u);
				if (showBody) {
					const auto& emList = useDispYaw ? dispExtras : extraMeshes;
					for (const auto& em : emList) {
						items.push_back({ &em.curPos, &em.curNorm, &em.curColor, &em.triangles });
					}
				}
				const std::vector<Nif::float3>* clothCols = &clothOutfitColor;
				if (viewMode == ViewMode::Shells) clothCols = &clothShellColor;
				else if (viewMode == ViewMode::Heatmap) clothCols = &cachedHeatColors;
				else if (viewMode == ViewMode::Crumple || viewMode == ViewMode::UvDiag) clothCols = &cachedCrumpleColors;
				else if (viewMode == ViewMode::SelfCol) clothCols = &cachedSelfColColors;
				items.push_back({ useDispYaw ? &dispPos : &renderPos, useDispYaw ? &dispNorm : &renderNorm, clothCols, &cooked.renderTriangles });

				OverlayPlaneMarkers planes{ waterActive, waterZ, curBenchActive, curBenchZ };
				const int leftW = (viewMode == ViewMode::UvDiag) ? static_cast<int>(winW / 2u) : static_cast<int>(winW);
				RenderScenePanelOrbit(
					canvas, 0, kViewTopBarH, leftW, viewPortH,
					cam, items, scenBoundsMin, scenBoundsMax,
					showColliders ? (useDispYaw ? &dispColliders : &curColliders) : nullptr, &planes);

				if (viewMode == ViewMode::UvDiag && cachedUvPreviewSize > 0 && !cachedUvPreviewRgba.empty()) {
					const int rx = leftW;
					const int rw = static_cast<int>(winW) - rx;
					canvas.StrokeRect(rx, kViewTopBarH, rx + rw, kViewTopBarH + viewPortH, 55, 62, 76);
					const int dstX = rx + (rw - static_cast<int>(cachedUvPreviewSize)) / 2;
					const int dstY = kViewTopBarH + (viewPortH - static_cast<int>(cachedUvPreviewSize)) / 2;
					const uint32_t s = cachedUvPreviewSize;
					for (uint32_t py = 0; py < s; ++py) {
						const int cy = dstY + static_cast<int>(py);
						if (cy < kViewTopBarH + 1 || cy >= kViewTopBarH + viewPortH - 1) continue;
						for (uint32_t px = 0; px < s; ++px) {
							const int cx = dstX + static_cast<int>(px);
							if (cx < rx + 1 || cx >= static_cast<int>(winW) - 1) continue;
							const size_t srcIdx = (static_cast<size_t>(py) * s + static_cast<size_t>(px)) * 4u;
							const size_t dstIdx = (static_cast<size_t>(cy) * canvas.width + static_cast<size_t>(cx)) * 4u;
							canvas.rgba[dstIdx + 0] = cachedUvPreviewRgba[srcIdx + 0];
							canvas.rgba[dstIdx + 1] = cachedUvPreviewRgba[srcIdx + 1];
							canvas.rgba[dstIdx + 2] = cachedUvPreviewRgba[srcIdx + 2];
							canvas.rgba[dstIdx + 3] = 255;
						}
					}
					canvas.StrokeRect(dstX - 1, dstY - 1, dstX + static_cast<int>(s) + 1, dstY + static_cast<int>(s) + 1, 70, 86, 112);
				}

				DrawViewHudCard(canvas, leftW, curEval.phaseLabel, simFrame, paused, smoothedFps, smoothedGpuUs,
					cachedDiag, cookCfg.material.bendCompliance, cookCfg.material.petticoatStrength, wetnessVal,
					selfColMode, selfColThickness, cachedSelfColDiag);
			}

			uiButtons = BuildViewToolbars(winW, winH, viewMode, activeScenIdx, paused, showColliders, showBody,
				effWindActive, waterActive, wetnessVal, curBlastActive || manualBlastAge >= 0, selfColMode);
			DrawViewToolbars(canvas, uiButtons, hoverX, hoverY);

			if (!viewport.Minimized()) {
				viewport.PresentRgba(canvas.rgba.data(), canvas.width, canvas.height);
			}

			if (saveShotNow) {
				saveShotNow = false;
				std::filesystem::path shotPath;
				for (uint32_t attempt = 0; attempt < 10000u; ++attempt) {
					char fname[32]{};
					std::snprintf(fname, sizeof(fname), "screenshot_%04u.png", shotCounter++);
					shotPath = exeDir / fname;
					if (!std::filesystem::exists(shotPath)) break;
				}
				std::string sErr;
				if (SavePngRgbaWic(shotPath, canvas.width, canvas.height, canvas.rgba, sErr)) {
					std::cout << "Saved screenshot: " << shotPath.string() << "\n";
				} else {
					std::cerr << "Screenshot save failed: " << sErr << "\n";
				}
			}

			++totalLoopFrames;
			if (autoExitFrames > 0 && totalLoopFrames >= autoExitFrames) {
				if (!screenshotPath.empty()) {
					std::string sErr;
					if (!SavePngRgbaWic(screenshotPath, canvas.width, canvas.height, canvas.rgba, sErr)) {
						std::cerr << "Auto-exit screenshot failed: " << sErr << "\n";
					}
				}
				viewport.Close();
				break;
			}

			const auto nowWall = std::chrono::steady_clock::now();
			const double elapsedMs = std::chrono::duration<double, std::milli>(nowWall - prevWall).count();
			if (autoExitFrames == 0) {
				const double targetMs = paused ? 16.0 : 16.6667;
				if (elapsedMs + 1.5 < targetMs) {
					Sleep(static_cast<DWORD>(targetMs - elapsedMs - 1.0));
				}
				while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prevWall).count() < targetMs) {}
			}
			const auto endWall = std::chrono::steady_clock::now();
			const double frameMs = std::max(0.1, std::chrono::duration<double, std::milli>(endWall - prevWall).count());
			prevWall = endWall;
			const double instFps = 1000.0 / frameMs;
			smoothedFps = 0.85 * smoothedFps + 0.15 * instFps;
		}
		return 0;
	}
}

int main(int argc, char** argv)
{
	ComInitGuard comGuard;
	if (argc < 2) {
		std::cerr << "Usage: ClothWorkbench.exe <inspect|simulate|view> [options]\n";
		return 1;
	}
	const std::string cmd = argv[1];
	std::vector<std::string> args;
	for (int i = 2; i < argc; ++i) args.emplace_back(argv[i]);

	if (cmd == "inspect") return RunInspect(args);
	if (cmd == "simulate") return RunSimulate(args);
	if (cmd == "view") return RunView(args);

	std::cerr << "Unknown subcommand: " << cmd << "\n";
	return 1;
}
