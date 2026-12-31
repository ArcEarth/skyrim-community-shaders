#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include <Windows.h>
#include <windowsx.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace ClothUi
{
	struct ViewportEvent
	{
		enum class Type
		{
			MouseDown,
			MouseUp,
			MouseMove,
			MouseWheel,
			KeyDown,
			Char
		};

		Type type = Type::MouseMove;
		int button = 0;   // 0 = left, 1 = right, 2 = middle
		int x = 0;
		int y = 0;
		int delta = 0;    // wheel delta (WHEEL_DELTA = 120)
		uint32_t vk = 0;
		char ch = 0;
		bool shift = false;
		bool ctrl = false;
	};

	/// Resizable Win32 viewport window with fast top-down 32-bit BGRA StretchDIBits blitting
	/// and non-blocking PeekMessage input event collection.
	class InteractiveViewport
	{
	public:
		static constexpr uint32_t kDefaultWidth = 1280;
		static constexpr uint32_t kDefaultHeight = 760;
		static constexpr uint32_t kMinWidth = 640;
		static constexpr uint32_t kMinHeight = 400;

		InteractiveViewport() = default;
		~InteractiveViewport()
		{
			Close();
		}

		InteractiveViewport(const InteractiveViewport&) = delete;
		InteractiveViewport& operator=(const InteractiveViewport&) = delete;

		bool Create(
			const wchar_t* title = L"ClothWorkbench \u2014 Interactive 3D Cloth Diagnostics",
			uint32_t width = kDefaultWidth,
			uint32_t height = kDefaultHeight,
			bool showWindow = true)
		{
			clientWidth_ = std::max(width, kMinWidth);
			clientHeight_ = std::max(height, kMinHeight);

			hInstance_ = GetModuleHandleW(nullptr);
			static const wchar_t* kClassName = L"ClothWorkbenchInteractiveViewportClass";

			WNDCLASSEXW wc{};
			wc.cbSize = sizeof(wc);
			wc.style = CS_HREDRAW | CS_VREDRAW;
			wc.lpfnWndProc = StaticWndProc;
			wc.hInstance = hInstance_;
			wc.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));
			wc.hbrBackground = nullptr;
			wc.lpszClassName = kClassName;
			RegisterClassExW(&wc);

			const DWORD style = WS_OVERLAPPEDWINDOW;
			RECT rc{ 0, 0, static_cast<LONG>(clientWidth_), static_cast<LONG>(clientHeight_) };
			AdjustWindowRectEx(&rc, style, FALSE, 0);

			hwnd_ = CreateWindowExW(
				0,
				kClassName,
				title,
				style,
				CW_USEDEFAULT,
				CW_USEDEFAULT,
				rc.right - rc.left,
				rc.bottom - rc.top,
				nullptr,
				nullptr,
				hInstance_,
				this);

			if (!hwnd_) {
				return false;
			}

			open_ = true;
			if (showWindow) {
				ShowWindow(hwnd_, SW_SHOWNORMAL);
				UpdateWindow(hwnd_);
				SetForegroundWindow(hwnd_);
				SetFocus(hwnd_);
			}
			return true;
		}

		void Close()
		{
			open_ = false;
			if (hwnd_) {
				HWND h = hwnd_;
				hwnd_ = nullptr;
				SetWindowLongPtrW(h, GWLP_USERDATA, 0);
				if (IsWindow(h)) {
					DestroyWindow(h);
				}
			}
		}

		bool IsOpen() const { return open_ && hwnd_ != nullptr; }
		bool Minimized() const { return minimized_; }
		uint32_t Width() const { return clientWidth_; }
		uint32_t Height() const { return clientHeight_; }
		int MouseX() const { return mouseX_; }
		int MouseY() const { return mouseY_; }
		bool LeftDown() const { return buttonsDown_[0]; }
		bool RightDown() const { return buttonsDown_[1]; }
		bool MiddleDown() const { return buttonsDown_[2]; }

		void PumpEvents(std::vector<ViewportEvent>& outEvents)
		{
			outEvents.clear();
			if (!hwnd_) return;
			MSG msg{};
			while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) {
				if (msg.message == WM_QUIT) {
					open_ = false;
					break;
				}
				TranslateMessage(&msg);
				DispatchMessageW(&msg);
			}
			if (!pendingEvents_.empty()) {
				outEvents.swap(pendingEvents_);
			}
		}

		void PresentRgba(const uint8_t* rgba, uint32_t w, uint32_t h)
		{
			if (!rgba || w == 0 || h == 0) return;
			const size_t pixCount = static_cast<size_t>(w) * static_cast<size_t>(h);
			bgra_.resize(pixCount * 4u);
			for (size_t i = 0; i < pixCount; ++i) {
				bgra_[i * 4 + 0] = rgba[i * 4 + 2];
				bgra_[i * 4 + 1] = rgba[i * 4 + 1];
				bgra_[i * 4 + 2] = rgba[i * 4 + 0];
				bgra_[i * 4 + 3] = rgba[i * 4 + 3];
			}
			bufWidth_ = w;
			bufHeight_ = h;

			if (hwnd_ && !minimized_) {
				HDC hdc = GetDC(hwnd_);
				if (hdc) {
					BlitBgra(hdc);
					ReleaseDC(hwnd_, hdc);
				}
			}
		}

	private:
		void BlitBgra(HDC hdc) const
		{
			if (bgra_.empty() || bufWidth_ == 0 || bufHeight_ == 0 || clientWidth_ == 0 || clientHeight_ == 0) {
				return;
			}
			BITMAPINFO bmi{};
			bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
			bmi.bmiHeader.biWidth = static_cast<LONG>(bufWidth_);
			bmi.bmiHeader.biHeight = -static_cast<LONG>(bufHeight_);
			bmi.bmiHeader.biPlanes = 1;
			bmi.bmiHeader.biBitCount = 32;
			bmi.bmiHeader.biCompression = BI_RGB;

			SetStretchBltMode(hdc, COLORONCOLOR);
			StretchDIBits(
				hdc,
				0, 0, static_cast<int>(clientWidth_), static_cast<int>(clientHeight_),
				0, 0, static_cast<int>(bufWidth_), static_cast<int>(bufHeight_),
				bgra_.data(),
				&bmi,
				DIB_RGB_COLORS,
				SRCCOPY);
		}

		void HandleMouseDown(int btn, LPARAM lParam)
		{
			mouseX_ = GET_X_LPARAM(lParam);
			mouseY_ = GET_Y_LPARAM(lParam);
			buttonsDown_[btn] = true;
			if (hwnd_) {
				SetFocus(hwnd_);
				SetCapture(hwnd_);
			}
			pendingEvents_.push_back({ ViewportEvent::Type::MouseDown, btn, mouseX_, mouseY_, 0, 0, 0, false, false });
		}

		void HandleMouseUp(int btn, WPARAM wParam, LPARAM lParam)
		{
			mouseX_ = GET_X_LPARAM(lParam);
			mouseY_ = GET_Y_LPARAM(lParam);
			buttonsDown_[btn] = false;
			if ((wParam & (MK_LBUTTON | MK_RBUTTON | MK_MBUTTON)) == 0 && GetCapture() == hwnd_) {
				ReleaseCapture();
			}
			pendingEvents_.push_back({ ViewportEvent::Type::MouseUp, btn, mouseX_, mouseY_, 0, 0, 0, false, false });
		}

		static LRESULT CALLBACK StaticWndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam)
		{
			InteractiveViewport* self = nullptr;
			if (msg == WM_NCCREATE) {
				auto* cs = reinterpret_cast<CREATESTRUCTW*>(lParam);
				self = reinterpret_cast<InteractiveViewport*>(cs->lpCreateParams);
				SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
			} else {
				self = reinterpret_cast<InteractiveViewport*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
			}
			if (self) {
				return self->WndProc(hwnd, msg, wParam, lParam);
			}
			return DefWindowProcW(hwnd, msg, wParam, lParam);
		}

		LRESULT WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam)
		{
			switch (msg) {
			case WM_GETMINMAXINFO: {
				auto* mmi = reinterpret_cast<MINMAXINFO*>(lParam);
				RECT rc{ 0, 0, static_cast<LONG>(kMinWidth), static_cast<LONG>(kMinHeight) };
				const DWORD style = static_cast<DWORD>(GetWindowLongPtrW(hwnd, GWL_STYLE));
				const DWORD exStyle = static_cast<DWORD>(GetWindowLongPtrW(hwnd, GWL_EXSTYLE));
				AdjustWindowRectEx(&rc, style, FALSE, exStyle);
				mmi->ptMinTrackSize.x = rc.right - rc.left;
				mmi->ptMinTrackSize.y = rc.bottom - rc.top;
				return 0;
			}
			case WM_SIZE: {
				if (wParam == SIZE_MINIMIZED) {
					minimized_ = true;
				} else {
					minimized_ = false;
					const uint32_t w = static_cast<uint32_t>(LOWORD(lParam));
					const uint32_t h = static_cast<uint32_t>(HIWORD(lParam));
					clientWidth_ = std::max(w, kMinWidth);
					clientHeight_ = std::max(h, kMinHeight);
				}
				return 0;
			}
			case WM_ERASEBKGND:
				return 1;
			case WM_PAINT: {
				PAINTSTRUCT ps{};
				HDC hdc = BeginPaint(hwnd, &ps);
				if (hdc) {
					BlitBgra(hdc);
				}
				EndPaint(hwnd, &ps);
				return 0;
			}
			case WM_LBUTTONDOWN:
				HandleMouseDown(0, lParam);
				return 0;
			case WM_LBUTTONUP:
				HandleMouseUp(0, wParam, lParam);
				return 0;
			case WM_RBUTTONDOWN:
				HandleMouseDown(1, lParam);
				return 0;
			case WM_RBUTTONUP:
				HandleMouseUp(1, wParam, lParam);
				return 0;
			case WM_MBUTTONDOWN:
				HandleMouseDown(2, lParam);
				return 0;
			case WM_MBUTTONUP:
				HandleMouseUp(2, wParam, lParam);
				return 0;
			case WM_MOUSEMOVE: {
				mouseX_ = GET_X_LPARAM(lParam);
				mouseY_ = GET_Y_LPARAM(lParam);
				pendingEvents_.push_back({ ViewportEvent::Type::MouseMove, 0, mouseX_, mouseY_, 0, 0, 0, false, false });
				return 0;
			}
			case WM_MOUSEWHEEL: {
				POINT pt{ GET_X_LPARAM(lParam), GET_Y_LPARAM(lParam) };
				ScreenToClient(hwnd, &pt);
				const int delta = GET_WHEEL_DELTA_WPARAM(wParam);
				pendingEvents_.push_back({ ViewportEvent::Type::MouseWheel, 0, pt.x, pt.y, delta, 0, 0, false, false });
				return 0;
			}
			case WM_CAPTURECHANGED:
				buttonsDown_[0] = buttonsDown_[1] = buttonsDown_[2] = false;
				return 0;
			case WM_KEYDOWN: {
				const bool shift = (GetKeyState(VK_SHIFT) & 0x8000) != 0;
				const bool ctrl = (GetKeyState(VK_CONTROL) & 0x8000) != 0;
				pendingEvents_.push_back({
					ViewportEvent::Type::KeyDown, 0, mouseX_, mouseY_, 0,
					static_cast<uint32_t>(wParam), 0, shift, ctrl });
				return 0;
			}
			case WM_CHAR: {
				if (wParam >= 32 && wParam < 127) {
					const bool shift = (GetKeyState(VK_SHIFT) & 0x8000) != 0;
					const bool ctrl = (GetKeyState(VK_CONTROL) & 0x8000) != 0;
					pendingEvents_.push_back({
						ViewportEvent::Type::Char, 0, mouseX_, mouseY_, 0,
						0, static_cast<char>(wParam), shift, ctrl });
				}
				return 0;
			}
			case WM_CLOSE:
				open_ = false;
				hwnd_ = nullptr;
				DestroyWindow(hwnd);
				return 0;
			case WM_DESTROY:
				open_ = false;
				hwnd_ = nullptr;
				PostQuitMessage(0);
				return 0;
			default:
				return DefWindowProcW(hwnd, msg, wParam, lParam);
			}
		}

		HINSTANCE hInstance_ = nullptr;
		HWND hwnd_ = nullptr;
		uint32_t clientWidth_ = kDefaultWidth;
		uint32_t clientHeight_ = kDefaultHeight;
		uint32_t bufWidth_ = 0;
		uint32_t bufHeight_ = 0;
		bool open_ = false;
		bool minimized_ = false;
		int mouseX_ = 0;
		int mouseY_ = 0;
		bool buttonsDown_[3] = { false, false, false };
		std::vector<uint8_t> bgra_;
		std::vector<ViewportEvent> pendingEvents_;
	};
}
