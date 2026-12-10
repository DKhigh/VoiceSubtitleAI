import copy
import ctypes
from ctypes import wintypes
import io
import os
import queue
import socket
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk
import winsound
from math import gcd
from pathlib import Path

# 윈도우 환경 경고 억제 및 UTF-8 출력을 먼저 강제함
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("PYTHONUTF8", "1")

import numpy as np
import pystray
import requests
import sounddevice as sd
import soundfile as sf
from PIL import Image, ImageDraw
from scipy.signal import resample_poly

from config_manager import (
    baseDir,
    loadConfig,
    modelCatalog,
    saveConfig,
    setupLogging,
)
from input_injector import injectText, injectedExtraInfo

clientLogger = setupLogging("VoicePTT.Client")

mutexName = "Local\\VoicePTT_Client_Mutex"

# Win32 후킹 및 창 제어 상수 정의
whKeyboardLl = 13
whMouseLl = 14
wmQuit = 0x0012
wmKeyDown = 0x0100
wmKeyUp = 0x0101
wmSysKeyDown = 0x0104
wmSysKeyUp = 0x0105
wmXButtonDown = 0x020B
wmXButtonUp = 0x020C
llkhfExtended = 0x01
llkhfInjected = 0x10
llmhfInjected = 0x01

gwlExStyle = -20
wsExTopmost = 0x00000008
wsExToolWindow = 0x00000080
wsExNoActivate = 0x08000000
swShowNoActivate = 4
hwndTopmost = -1
swpNoSize = 0x0001
swpNoMove = 0x0002
swpNoActivate = 0x0010
swpShowWindow = 0x0040
spiGetWorkArea = 0x0030

lresultType = ctypes.c_ssize_t
wparamType = ctypes.c_size_t
lparamType = ctypes.c_ssize_t
ulongPtrType = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32
hookProcType = ctypes.WINFUNCTYPE(lresultType, ctypes.c_int, wparamType, lparamType)

user32Dll = ctypes.WinDLL("user32", use_last_error=True)
kernel32Dll = ctypes.WinDLL("kernel32", use_last_error=True)


class KbdLlHookStruct(ctypes.Structure):
    _fields_ = [
        ("vkCode", wintypes.DWORD),
        ("scanCode", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ulongPtrType),
    ]


class MsLlHookStruct(ctypes.Structure):
    _fields_ = [
        ("pt", wintypes.POINT),
        ("mouseData", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ulongPtrType),
    ]


class WinRect(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]


user32Dll.SetWindowsHookExW.argtypes = (ctypes.c_int, hookProcType, ctypes.c_void_p, wintypes.DWORD)
user32Dll.SetWindowsHookExW.restype = ctypes.c_void_p
user32Dll.CallNextHookEx.argtypes = (ctypes.c_void_p, ctypes.c_int, wparamType, lparamType)
user32Dll.CallNextHookEx.restype = lresultType
user32Dll.UnhookWindowsHookEx.argtypes = (ctypes.c_void_p,)
user32Dll.UnhookWindowsHookEx.restype = wintypes.BOOL
user32Dll.GetMessageW.argtypes = (ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT)
user32Dll.GetMessageW.restype = wintypes.BOOL
user32Dll.TranslateMessage.argtypes = (ctypes.POINTER(wintypes.MSG),)
user32Dll.TranslateMessage.restype = wintypes.BOOL
user32Dll.DispatchMessageW.argtypes = (ctypes.POINTER(wintypes.MSG),)
user32Dll.DispatchMessageW.restype = lresultType
user32Dll.PostThreadMessageW.argtypes = (wintypes.DWORD, wintypes.UINT, wparamType, lparamType)
user32Dll.PostThreadMessageW.restype = wintypes.BOOL
user32Dll.GetWindowLongW.argtypes = (wintypes.HWND, ctypes.c_int)
user32Dll.GetWindowLongW.restype = ctypes.c_long
user32Dll.SetWindowLongW.argtypes = (wintypes.HWND, ctypes.c_int, ctypes.c_long)
user32Dll.SetWindowLongW.restype = ctypes.c_long
user32Dll.ShowWindow.argtypes = (wintypes.HWND, ctypes.c_int)
user32Dll.ShowWindow.restype = wintypes.BOOL
user32Dll.SetWindowPos.argtypes = (
    wintypes.HWND,
    wintypes.HWND,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_int,
    wintypes.UINT,
)
user32Dll.SetWindowPos.restype = wintypes.BOOL
user32Dll.SystemParametersInfoW.argtypes = (wintypes.UINT, wintypes.UINT, ctypes.c_void_p, wintypes.UINT)
user32Dll.SystemParametersInfoW.restype = wintypes.BOOL

kernel32Dll.GetCurrentThreadId.argtypes = ()
kernel32Dll.GetCurrentThreadId.restype = wintypes.DWORD
kernel32Dll.GetModuleHandleW.argtypes = (wintypes.LPCWSTR,)
kernel32Dll.GetModuleHandleW.restype = ctypes.c_void_p

modifierVkMap = {
    0x10: "shift",
    0xA0: "shift",
    0xA1: "shift",
    0x11: "ctrl",
    0xA2: "ctrl",
    0xA3: "ctrl",
    0x12: "alt",
    0xA4: "alt",
    0xA5: "alt",
    0x5B: "win",
    0x5C: "win",
}

vkNameMap = {
    0x08: "Backspace",
    0x09: "Tab",
    0x0D: "Enter",
    0x13: "Pause",
    0x14: "CapsLock",
    0x15: "한/영",
    0x19: "한자",
    0x1B: "Esc",
    0x20: "Space",
    0x21: "PageUp",
    0x22: "PageDown",
    0x23: "End",
    0x24: "Home",
    0x25: "Left",
    0x26: "Up",
    0x27: "Right",
    0x28: "Down",
    0x2C: "PrintScreen",
    0x2D: "Insert",
    0x2E: "Delete",
    0x5B: "좌측 Win",
    0x5C: "우측 Win",
    0x5D: "Menu",
    0x90: "NumLock",
    0x91: "ScrollLock",
    0xA0: "좌측 Shift",
    0xA1: "우측 Shift",
    0xA2: "좌측 Ctrl",
    0xA3: "우측 Ctrl",
    0xA4: "좌측 Alt",
    0xA5: "우측 Alt",
    0xBA: ";",
    0xBB: "=",
    0xBC: ",",
    0xBD: "-",
    0xBE: ".",
    0xBF: "/",
    0xC0: "`",
    0xDB: "[",
    0xDC: "\\",
    0xDD: "]",
    0xDE: "'",
    0xFF: "우측 Fn",
}
for _idx in range(1, 25):
    vkNameMap[0x6F + _idx] = f"F{_idx}"
for _code in range(0x30, 0x3A):
    vkNameMap[_code] = chr(_code)
for _code in range(0x41, 0x5B):
    vkNameMap[_code] = chr(_code)


def formatKeyToken(vkCode, scanCode=0, isExtended=False):
    # 가상 키 코드와 스캔 코드를 사람이 읽기 쉬운 키 이름으로 변환함
    if vkCode in (0, 255):
        if scanCode > 0:
            return f"우측 Fn/특수키 (VK={vkCode}, SC=0x{scanCode:02X})"
        return "우측 Fn (기본 · 신호 미감지 시 변경 필요)"
    if vkCode == 0x0D and isExtended:
        return "Numpad Enter"
    return vkNameMap.get(vkCode, f"VK_0x{vkCode:02X}")


def formatHotkeyLabel(hotkeyCfg):
    # 단축키 설정 객체를 화면 표시용 문자열로 만듦
    if not isinstance(hotkeyCfg, dict):
        return "미지정"
    if hotkeyCfg.get("kind") == "mouse":
        btn = hotkeyCfg.get("mouseButton")
        if btn == "XBUTTON1":
            return "Mouse4 (측면 뒤로)"
        if btn == "XBUTTON2":
            return "Mouse5 (측면 앞으로)"
        return str(hotkeyCfg.get("label") or btn or "마우스 버튼")

    vkCode = int(hotkeyCfg.get("vkCode", 255) or 0)
    scanCode = int(hotkeyCfg.get("scanCode", 0) or 0)
    isExt = bool(hotkeyCfg.get("isExtended", False))
    mods = hotkeyCfg.get("modifiers") or []
    modTitles = {"ctrl": "Ctrl", "shift": "Shift", "alt": "Alt", "win": "Win"}
    parts = [modTitles[m] for m in ("ctrl", "shift", "alt", "win") if m in mods]
    parts.append(formatKeyToken(vkCode, scanCode, isExt))
    return " + ".join(parts)


def matchesKeyboardHotkey(hotkeyCfg, vkCode, scanCode, isExtended, pressedMods):
    # 현재 키 이벤트가 설정된 키보드 PTT 단축키와 일치하는지 판정함
    if not isinstance(hotkeyCfg, dict) or hotkeyCfg.get("kind") != "keyboard":
        return False

    targetVk = int(hotkeyCfg.get("vkCode", -1))
    targetScan = int(hotkeyCfg.get("scanCode", 0) or 0)
    targetMods = set(hotkeyCfg.get("modifiers") or [])

    if vkCode != targetVk:
        return False

    if targetVk in (0, 255):
        if targetScan > 0 and scanCode != targetScan:
            return False
        return set(pressedMods) == targetMods

    if targetVk not in modifierVkMap:
        if bool(hotkeyCfg.get("isExtended", False)) != bool(isExtended):
            return False
    return set(pressedMods) == targetMods


class GlobalInputHook:
    # Win32 Low-Level 키보드/마우스 후킹으로 전역 PTT 입력을 감지하고 소비(suppress)함
    def __init__(self, hotkeyCfg, onPttDown, onPttUp):
        self.lock = threading.Lock()
        self.hotkeyCfg = copy.deepcopy(hotkeyCfg)
        self.onPttDown = onPttDown
        self.onPttUp = onPttUp

        self.kbHookHandle = None
        self.msHookHandle = None
        self.hookThread = None
        self.hookThreadId = None
        self.startedEvent = threading.Event()
        self.startError = None

        self.pressedModVks = set()
        self.isPttActive = False
        self.activeTriggerKind = None
        self.activeKeyPair = None
        self.activeMouseBtn = None

        self.recordingActive = False
        self.recordCallback = None
        self.pendingModifierRecord = None

        # 콜백 객체가 GC로 수거되지 않도록 인스턴스에 보관함
        self.kbProcRef = hookProcType(self._keyboardProc)
        self.msProcRef = hookProcType(self._mouseProc)

    def updateHotkey(self, newHotkeyCfg):
        # 설정 변경 시 실행 중인 후킹에 새 단축키를 즉시 반영함
        with self.lock:
            self.hotkeyCfg = copy.deepcopy(newHotkeyCfg)

    def beginHotkeyRecord(self, callback):
        # 다음 키보드/마우스 측면 버튼 입력 1회를 새 PTT 단축키로 녹화함
        with self.lock:
            self.recordingActive = True
            self.recordCallback = callback
            self.pendingModifierRecord = None

    def cancelHotkeyRecord(self):
        # 단축키 녹화 모드를 취소함
        with self.lock:
            self.recordingActive = False
            self.recordCallback = None
            self.pendingModifierRecord = None

    def _currentModifierSetLocked(self):
        # 현재 눌린 수정자 키 VK 집합을 논리 이름 집합으로 변환함
        mods = set()
        for vk in self.pressedModVks:
            modName = modifierVkMap.get(vk)
            if modName:
                mods.add(modName)
        return mods

    def _finishRecordLocked(self, recordedCfg):
        # 녹화된 단축키를 콜백으로 전달하고 녹화 상태를 종료함
        cb = self.recordCallback
        self.recordingActive = False
        self.recordCallback = None
        self.pendingModifierRecord = None
        if cb is not None:
            threading.Thread(target=cb, args=(recordedCfg,), daemon=True).start()

    def _keyboardProc(self, nCode, wParam, lParam):
        if nCode < 0:
            return user32Dll.CallNextHookEx(self.kbHookHandle, nCode, wParam, lParam)

        info = ctypes.cast(lParam, ctypes.POINTER(KbdLlHookStruct)).contents
        if (info.flags & llkhfInjected) or info.dwExtraInfo == injectedExtraInfo:
            return user32Dll.CallNextHookEx(self.kbHookHandle, nCode, wParam, lParam)

        vkCode = int(info.vkCode)
        scanCode = int(info.scanCode)
        isExtended = bool(info.flags & llkhfExtended)
        isKeyUp = wParam in (wmKeyUp, wmSysKeyUp)
        isKeyDown = wParam in (wmKeyDown, wmSysKeyDown)

        suppressEvent = False
        triggerAction = None

        with self.lock:
            isModKey = vkCode in modifierVkMap
            if isKeyDown and isModKey:
                self.pressedModVks.add(vkCode)
            elif isKeyUp and isModKey:
                self.pressedModVks.discard(vkCode)

            pressedMods = self._currentModifierSetLocked()

            if self.recordingActive:
                if isKeyDown:
                    if vkCode == 0x1B and not pressedMods:
                        suppressEvent = True
                        self._finishRecordLocked(None)
                    elif isModKey:
                        self.pendingModifierRecord = (vkCode, scanCode, isExtended)
                    else:
                        self.pendingModifierRecord = None
                        modList = [m for m in ("ctrl", "shift", "alt", "win") if m in pressedMods]
                        recorded = {
                            "kind": "keyboard",
                            "vkCode": vkCode,
                            "scanCode": scanCode,
                            "isExtended": isExtended,
                            "modifiers": modList,
                            "mouseButton": None,
                        }
                        recorded["label"] = formatHotkeyLabel(recorded)
                        suppressEvent = True
                        self._finishRecordLocked(recorded)
                elif isKeyUp and self.pendingModifierRecord is not None:
                    pendVk, pendScan, pendExt = self.pendingModifierRecord
                    if vkCode == pendVk:
                        recorded = {
                            "kind": "keyboard",
                            "vkCode": pendVk,
                            "scanCode": pendScan,
                            "isExtended": pendExt,
                            "modifiers": [],
                            "mouseButton": None,
                        }
                        recorded["label"] = formatHotkeyLabel(recorded)
                        suppressEvent = True
                        self._finishRecordLocked(recorded)
            else:
                if isKeyDown:
                    if self.isPttActive and self.activeTriggerKind == "keyboard":
                        if (vkCode, scanCode) == self.activeKeyPair:
                            suppressEvent = True
                    elif not self.isPttActive and matchesKeyboardHotkey(
                        self.hotkeyCfg, vkCode, scanCode, isExtended, pressedMods
                    ):
                        self.isPttActive = True
                        self.activeTriggerKind = "keyboard"
                        self.activeKeyPair = (vkCode, scanCode)
                        suppressEvent = True
                        triggerAction = "down"
                elif isKeyUp:
                    if self.isPttActive and self.activeTriggerKind == "keyboard":
                        if (vkCode, scanCode) == self.activeKeyPair:
                            self.isPttActive = False
                            self.activeTriggerKind = None
                            self.activeKeyPair = None
                            suppressEvent = True
                            triggerAction = "up"

        if triggerAction == "down":
            threading.Thread(target=self.onPttDown, daemon=True).start()
        elif triggerAction == "up":
            threading.Thread(target=self.onPttUp, daemon=True).start()

        if suppressEvent:
            return 1
        return user32Dll.CallNextHookEx(self.kbHookHandle, nCode, wParam, lParam)

    def _mouseProc(self, nCode, wParam, lParam):
        if nCode < 0:
            return user32Dll.CallNextHookEx(self.msHookHandle, nCode, wParam, lParam)

        if wParam not in (wmXButtonDown, wmXButtonUp):
            return user32Dll.CallNextHookEx(self.msHookHandle, nCode, wParam, lParam)

        info = ctypes.cast(lParam, ctypes.POINTER(MsLlHookStruct)).contents
        if (info.flags & llmhfInjected) or info.dwExtraInfo == injectedExtraInfo:
            return user32Dll.CallNextHookEx(self.msHookHandle, nCode, wParam, lParam)

        xBtnNum = (int(info.mouseData) >> 16) & 0xFFFF
        if xBtnNum == 1:
            btnName = "XBUTTON1"
        elif xBtnNum == 2:
            btnName = "XBUTTON2"
        else:
            return user32Dll.CallNextHookEx(self.msHookHandle, nCode, wParam, lParam)

        suppressEvent = False
        triggerAction = None

        with self.lock:
            if self.recordingActive:
                if wParam == wmXButtonDown:
                    recorded = {
                        "kind": "mouse",
                        "vkCode": None,
                        "scanCode": None,
                        "isExtended": False,
                        "modifiers": [],
                        "mouseButton": btnName,
                    }
                    recorded["label"] = formatHotkeyLabel(recorded)
                    suppressEvent = True
                    self._finishRecordLocked(recorded)
            else:
                if self.hotkeyCfg.get("kind") == "mouse" and self.hotkeyCfg.get("mouseButton") == btnName:
                    if wParam == wmXButtonDown:
                        suppressEvent = True
                        if not self.isPttActive:
                            self.isPttActive = True
                            self.activeTriggerKind = "mouse"
                            self.activeMouseBtn = btnName
                            triggerAction = "down"
                    elif wParam == wmXButtonUp:
                        suppressEvent = True
                        if (
                            self.isPttActive
                            and self.activeTriggerKind == "mouse"
                            and self.activeMouseBtn == btnName
                        ):
                            self.isPttActive = False
                            self.activeTriggerKind = None
                            self.activeMouseBtn = None
                            triggerAction = "up"

        if triggerAction == "down":
            threading.Thread(target=self.onPttDown, daemon=True).start()
        elif triggerAction == "up":
            threading.Thread(target=self.onPttUp, daemon=True).start()

        if suppressEvent:
            return 1
        return user32Dll.CallNextHookEx(self.msHookHandle, nCode, wParam, lParam)

    def _hookLoop(self):
        # 전용 스레드에서 키보드/마우스 전역 훅을 설치하고 Win32 메시지 루프를 돌림
        self.hookThreadId = kernel32Dll.GetCurrentThreadId()
        hMod = kernel32Dll.GetModuleHandleW(None)

        self.kbHookHandle = user32Dll.SetWindowsHookExW(whKeyboardLl, self.kbProcRef, hMod, 0)
        if not self.kbHookHandle:
            errCode = ctypes.get_last_error()
            self.startError = RuntimeError(
                f"전역 키보드 훅(WH_KEYBOARD_LL)을 등록하지 못했어요 (오류 코드={errCode})."
            )
            self.startedEvent.set()
            return

        self.msHookHandle = user32Dll.SetWindowsHookExW(whMouseLl, self.msProcRef, hMod, 0)
        if not self.msHookHandle:
            errCode = ctypes.get_last_error()
            user32Dll.UnhookWindowsHookEx(self.kbHookHandle)
            self.kbHookHandle = None
            self.startError = RuntimeError(
                f"전역 마우스 훅(WH_MOUSE_LL)을 등록하지 못했어요 (오류 코드={errCode})."
            )
            self.startedEvent.set()
            return

        self.startedEvent.set()
        msg = wintypes.MSG()
        try:
            while user32Dll.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                user32Dll.TranslateMessage(ctypes.byref(msg))
                user32Dll.DispatchMessageW(ctypes.byref(msg))
        finally:
            if self.msHookHandle:
                user32Dll.UnhookWindowsHookEx(self.msHookHandle)
                self.msHookHandle = None
            if self.kbHookHandle:
                user32Dll.UnhookWindowsHookEx(self.kbHookHandle)
                self.kbHookHandle = None

    def start(self):
        # 전역 후킹 스레드를 시작하고 훅 등록 완료까지 대기함
        self.startedEvent.clear()
        self.startError = None
        self.hookThread = threading.Thread(target=self._hookLoop, daemon=True)
        self.hookThread.start()
        self.startedEvent.wait(timeout=3.0)
        if self.startError is not None:
            raise self.startError

    def stop(self):
        # 메시지 루프에 종료 메시지를 보내 전역 훅을 안전하게 해제함
        if self.hookThreadId:
            try:
                user32Dll.PostThreadMessageW(self.hookThreadId, wmQuit, 0, 0)
            except Exception:
                pass
        if self.hookThread and self.hookThread.is_alive():
            self.hookThread.join(timeout=1.5)


def listInputDevices():
    # 사용 가능한 마이크 입력 장치 목록을 (표시 이름, 인덱스, 원본 이름) 튜플로 반환함
    items = [("시스템 기본 마이크", None, "")]
    try:
        devices = sd.query_devices()
        hostApis = sd.query_hostapis()
    except Exception as exc:
        clientLogger.warning(f"오디오 입력 장치 목록 조회 실패: {exc}")
        return items

    for idx, dev in enumerate(devices):
        if int(dev.get("max_input_channels", 0)) <= 0:
            continue
        devName = str(dev.get("name", f"Device {idx}")).strip()
        hostIdx = int(dev.get("hostapi", 0))
        hostName = ""
        if 0 <= hostIdx < len(hostApis):
            hostName = str(hostApis[hostIdx].get("name", "")).strip()
        label = f"[{idx}] {devName} ({hostName})" if hostName else f"[{idx}] {devName}"
        items.append((label, idx, devName))
    return items


class AudioRecorder:
    # sounddevice를 이용해 단축키를 누르는 동안만 16kHz 모노 음성을 녹음함
    def __init__(self):
        self.lock = threading.Lock()
        self.stream = None
        self.frames = []
        self.isRecording = False
        self.startTime = 0.0
        self.activeSampleRate = 16000

    def _resolveDeviceIndex(self, devIndex, devName):
        # 설정된 장치 인덱스와 이름이 유효한 입력 장치인지 확인하고 아니면 기본 장치를 씀
        try:
            devices = sd.query_devices()
        except Exception:
            return None

        if devIndex is not None and 0 <= devIndex < len(devices):
            dev = devices[devIndex]
            if int(dev.get("max_input_channels", 0)) > 0:
                if not devName or str(dev.get("name", "")).strip() == devName:
                    return devIndex

        if devName:
            for idx, dev in enumerate(devices):
                if int(dev.get("max_input_channels", 0)) > 0 and str(dev.get("name", "")).strip() == devName:
                    return idx
        return None

    def start(self, devIndex=None, devName=""):
        # 마이크 입력 스트림을 열어 녹음을 시작함
        with self.lock:
            if self.isRecording:
                return
            self.frames = []
            resolvedIdx = self._resolveDeviceIndex(devIndex, devName)
            candidateRates = [16000]
            try:
                devInfo = sd.query_devices(resolvedIdx, "input")
                defaultSr = int(round(float(devInfo.get("default_samplerate", 16000))))
                if defaultSr not in candidateRates and defaultSr > 0:
                    candidateRates.append(defaultSr)
            except Exception:
                pass

            lastExc = None
            openedStream = None
            chosenSr = 16000
            for srVal in candidateRates:
                try:
                    def audioCallback(indata, frameCount, timeInfo, statusFlags):
                        if statusFlags:
                            clientLogger.debug(f"오디오 스트림 상태: {statusFlags}")
                        self.frames.append(indata.copy())

                    streamObj = sd.InputStream(
                        samplerate=srVal,
                        channels=1,
                        dtype="float32",
                        device=resolvedIdx,
                        callback=audioCallback,
                    )
                    streamObj.start()
                    openedStream = streamObj
                    chosenSr = srVal
                    break
                except Exception as exc:
                    lastExc = exc

            if openedStream is None:
                raise RuntimeError(
                    f"마이크 녹음을 시작하지 못했어요. 입력 장치 연결 상태를 확인해 주세요. (원인: {lastExc})"
                ) from lastExc

            self.stream = openedStream
            self.activeSampleRate = chosenSr
            self.startTime = time.perf_counter()
            self.isRecording = True

    def stopAndGetWavBytes(self):
        # 녹음을 끝내고 16kHz 모노 WAV 바이트와 홀드 시간(초)을 반환함
        with self.lock:
            if not self.isRecording:
                return None, 0.0
            streamObj = self.stream
            self.stream = None
            self.isRecording = False
            heldSec = time.perf_counter() - self.startTime
            capturedFrames = list(self.frames)
            self.frames = []
            srVal = self.activeSampleRate

        if streamObj is not None:
            try:
                streamObj.stop()
            except Exception:
                pass
            try:
                streamObj.close()
            except Exception:
                pass

        if not capturedFrames:
            return None, heldSec

        audioNp = np.concatenate(capturedFrames, axis=0)
        if audioNp.ndim > 1:
            audioNp = audioNp.mean(axis=1)
        audioNp = np.ascontiguousarray(audioNp, dtype=np.float32)

        targetSr = 16000
        if srVal != targetSr and audioNp.size > 0:
            factorGcd = gcd(int(srVal), targetSr)
            audioNp = resample_poly(audioNp, targetSr // factorGcd, int(srVal) // factorGcd).astype(np.float32)

        wavBuf = io.BytesIO()
        sf.write(wavBuf, audioNp, targetSr, subtype="PCM_16", format="WAV")
        return wavBuf.getvalue(), heldSec

    def abort(self):
        # 종료 시 열린 녹음 스트림을 즉시 닫음
        with self.lock:
            streamObj = self.stream
            self.stream = None
            self.isRecording = False
            self.frames = []
        if streamObj is not None:
            try:
                streamObj.stop()
            except Exception:
                pass
            try:
                streamObj.close()
            except Exception:
                pass


class StatusBadge:
    # 활성 창의 포커스를 빼앗지 않는 화면 오른쪽 아래 미니 상태 배지임
    def __init__(self, root):
        self.root = root
        self.hideAfterId = None
        self.hwnd = None

        self.win = tk.Toplevel(root)
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.configure(bg="#111827")

        self.frame = tk.Frame(
            self.win,
            bg="#111827",
            highlightbackground="#374151",
            highlightthickness=1,
            padx=12,
            pady=7,
        )
        self.frame.pack(fill="both", expand=True)

        self.dotCanvas = tk.Canvas(self.frame, width=10, height=10, bg="#111827", highlightthickness=0)
        self.dotCanvas.pack(side="left", padx=(0, 8))
        self.dotId = self.dotCanvas.create_oval(1, 1, 9, 9, fill="#ef4444", outline="")

        self.textVar = tk.StringVar(value="")
        self.label = tk.Label(
            self.frame,
            textvariable=self.textVar,
            bg="#111827",
            fg="#f9fafb",
            font=("Malgun Gothic", 9, "bold"),
        )
        self.label.pack(side="left")

        self.win.update_idletasks()
        self.win.withdraw()

    def _applyNoActivateStyle(self):
        # WS_EX_NOACTIVATE 스타일을 적용해 배지가 떠도 입력 포커스가 넘어가지 않게 함
        if self.hwnd is None:
            self.win.update_idletasks()
            self.hwnd = self.win.winfo_id()
            exStyle = user32Dll.GetWindowLongW(self.hwnd, gwlExStyle)
            newStyle = exStyle | wsExNoActivate | wsExToolWindow | wsExTopmost
            user32Dll.SetWindowLongW(self.hwnd, gwlExStyle, newStyle)

    def _positionBottomRight(self):
        # 작업 표시줄 위 오른쪽 아래 구석에 배지를 배치함
        self.win.update_idletasks()
        w = self.win.winfo_reqwidth()
        h = self.win.winfo_reqheight()
        workRect = WinRect()
        if user32Dll.SystemParametersInfoW(spiGetWorkArea, 0, ctypes.byref(workRect), 0):
            rightX = workRect.right
            bottomY = workRect.bottom
        else:
            rightX = self.root.winfo_screenwidth()
            bottomY = self.root.winfo_screenheight() - 40

        posX = max(8, rightX - w - 18)
        posY = max(8, bottomY - h - 18)
        self.win.geometry(f"{w}x{h}+{posX}+{posY}")

    def showState(self, text, dotColor, autoHideMs=0):
        # 상태 문구와 점 색상을 갱신하고 포커스 이동 없이 배지를 띄움
        if self.hideAfterId is not None:
            try:
                self.root.after_cancel(self.hideAfterId)
            except Exception:
                pass
            self.hideAfterId = None

        self.textVar.set(text)
        self.dotCanvas.itemconfig(self.dotId, fill=dotColor)
        self._applyNoActivateStyle()
        self._positionBottomRight()
        user32Dll.ShowWindow(self.hwnd, swShowNoActivate)
        user32Dll.SetWindowPos(
            self.hwnd,
            hwndTopmost,
            0,
            0,
            0,
            0,
            swpNoMove | swpNoSize | swpNoActivate | swpShowWindow,
        )

        if autoHideMs > 0:
            self.hideAfterId = self.root.after(autoHideMs, self.hide)

    def hide(self):
        # 미니 상태 배지를 숨김
        if self.hideAfterId is not None:
            try:
                self.root.after_cancel(self.hideAfterId)
            except Exception:
                pass
            self.hideAfterId = None
        try:
            self.win.withdraw()
        except Exception:
            pass


class SettingsWindow:
    # 단축키 녹화, 모델, 변환 모드, 마이크, 알림 옵션을 설정하는 가벼운 tkinter 창임
    def __init__(self, root, appController):
        self.root = root
        self.appController = appController
        self.deviceItems = []
        self.pendingHotkey = None
        self.isRecordingHotkey = False
        self.isSaving = False

        self.win = tk.Toplevel(root)
        self.win.title("VoicePTT 설정")
        self.win.resizable(False, False)
        self.win.protocol("WM_DELETE_WINDOW", self.hide)
        self.win.withdraw()

        mainFrame = ttk.Frame(self.win, padding=16)
        mainFrame.pack(fill="both", expand=True)

        # 단축키 설정 행
        ttk.Label(mainFrame, text="PTT 단축키", font=("Malgun Gothic", 9, "bold")).grid(
            row=0, column=0, sticky="w", pady=(0, 8)
        )
        hotkeyRow = ttk.Frame(mainFrame)
        hotkeyRow.grid(row=0, column=1, sticky="ew", padx=(12, 0), pady=(0, 8))
        self.hotkeyVar = tk.StringVar(value="")
        self.hotkeyDisplay = ttk.Entry(hotkeyRow, textvariable=self.hotkeyVar, state="readonly", width=34)
        self.hotkeyDisplay.pack(side="left", fill="x", expand=True)
        self.recordBtn = ttk.Button(hotkeyRow, text="단축키 변경(녹화)", command=self._onRecordClick)
        self.recordBtn.pack(side="left", padx=(8, 0))

        # 모델 선택 행
        ttk.Label(mainFrame, text="음성 모델", font=("Malgun Gothic", 9, "bold")).grid(
            row=1, column=0, sticky="w", pady=(0, 8)
        )
        self.modelEntries = [(info["label"], mId) for mId, info in modelCatalog.items()]
        self.modelVar = tk.StringVar(value="")
        self.modelCombo = ttk.Combobox(
            mainFrame,
            textvariable=self.modelVar,
            values=[label for label, _ in self.modelEntries],
            state="readonly",
            width=46,
        )
        self.modelCombo.grid(row=1, column=1, sticky="ew", padx=(12, 0), pady=(0, 8))

        # 언어 선택 행
        ttk.Label(mainFrame, text="인식 언어", font=("Malgun Gothic", 9, "bold")).grid(
            row=2, column=0, sticky="w", pady=(0, 8)
        )
        self.langEntries = [("한국어 (ko)", "ko"), ("자동 감지 (auto)", "auto")]
        self.langVar = tk.StringVar(value="")
        self.langCombo = ttk.Combobox(
            mainFrame,
            textvariable=self.langVar,
            values=[label for label, _ in self.langEntries],
            state="readonly",
            width=46,
        )
        self.langCombo.grid(row=2, column=1, sticky="ew", padx=(12, 0), pady=(0, 8))

        # 변환 모드 선택 행
        ttk.Label(mainFrame, text="변환 모드", font=("Malgun Gothic", 9, "bold")).grid(
            row=3, column=0, sticky="w", pady=(0, 8)
        )
        self.modeEntries = [("정리 모드 (clean)", "clean"), ("원문 그대로 (verbatim)", "verbatim")]
        self.modeVar = tk.StringVar(value="")
        self.modeCombo = ttk.Combobox(
            mainFrame,
            textvariable=self.modeVar,
            values=[label for label, _ in self.modeEntries],
            state="readonly",
            width=46,
        )
        self.modeCombo.grid(row=3, column=1, sticky="ew", padx=(12, 0), pady=(0, 8))

        # 마이크 장치 선택 행
        ttk.Label(mainFrame, text="마이크 입력 장치", font=("Malgun Gothic", 9, "bold")).grid(
            row=4, column=0, sticky="w", pady=(0, 8)
        )
        micRow = ttk.Frame(mainFrame)
        micRow.grid(row=4, column=1, sticky="ew", padx=(12, 0), pady=(0, 8))
        self.micVar = tk.StringVar(value="")
        self.micCombo = ttk.Combobox(micRow, textvariable=self.micVar, state="readonly", width=36)
        self.micCombo.pack(side="left", fill="x", expand=True)
        self.refreshMicBtn = ttk.Button(micRow, text="새로고침", command=self._refreshDevices)
        self.refreshMicBtn.pack(side="left", padx=(8, 0))

        # 최소 홀드 시간 행
        ttk.Label(mainFrame, text="최소 홀드 시간 (초)", font=("Malgun Gothic", 9, "bold")).grid(
            row=5, column=0, sticky="w", pady=(0, 8)
        )
        self.minHoldVar = tk.StringVar(value="0.25")
        self.minHoldSpin = ttk.Spinbox(
            mainFrame,
            from_=0.05,
            to=3.0,
            increment=0.05,
            textvariable=self.minHoldVar,
            width=10,
        )
        self.minHoldSpin.grid(row=5, column=1, sticky="w", padx=(12, 0), pady=(0, 8))

        # 옵션 체크박스 묶음
        self.autoEnterVar = tk.BooleanVar(value=False)
        self.beepVar = tk.BooleanVar(value=True)
        self.badgeVar = tk.BooleanVar(value=True)

        optsFrame = ttk.Frame(mainFrame)
        optsFrame.grid(row=6, column=0, columnspan=2, sticky="w", pady=(4, 10))
        ttk.Checkbutton(optsFrame, text="입력 후 자동 Enter 전송", variable=self.autoEnterVar).pack(anchor="w", pady=2)
        ttk.Checkbutton(optsFrame, text="녹음·완료 짧은 비프음 알림", variable=self.beepVar).pack(anchor="w", pady=2)
        ttk.Checkbutton(optsFrame, text="화면 구석 미니 상태 배지 표시", variable=self.badgeVar).pack(anchor="w", pady=2)

        # 상태 문구와 저장/닫기 버튼 행
        self.statusVar = tk.StringVar(value="")
        self.statusLbl = ttk.Label(mainFrame, textvariable=self.statusVar, font=("Malgun Gothic", 9))
        self.statusLbl.grid(row=7, column=0, columnspan=2, sticky="w", pady=(0, 10))

        btnRow = ttk.Frame(mainFrame)
        btnRow.grid(row=8, column=0, columnspan=2, sticky="e")
        self.saveBtn = ttk.Button(btnRow, text="저장 및 적용", command=self._onSaveClick)
        self.saveBtn.pack(side="left", padx=(0, 8))
        self.closeBtn = ttk.Button(btnRow, text="닫기", command=self.hide)
        self.closeBtn.pack(side="left")

        mainFrame.columnconfigure(1, weight=1)

    def _refreshDevices(self, targetIdx=None, targetName=""):
        # 마이크 입력 장치 드롭다운 목록을 최신 상태로 갱신함
        self.deviceItems = listInputDevices()
        self.micCombo["values"] = [label for label, _, _ in self.deviceItems]

        chosenLabel = self.deviceItems[0][0]
        if targetIdx is not None:
            for label, idx, devName in self.deviceItems:
                if idx == targetIdx and (not targetName or devName == targetName):
                    chosenLabel = label
                    break
        elif targetName:
            for label, _, devName in self.deviceItems:
                if devName == targetName:
                    chosenLabel = label
                    break
        self.micVar.set(chosenLabel)

    def loadFromConfig(self, cfg):
        # 현재 설정 값을 창 컨트롤에 반영함
        self.pendingHotkey = copy.deepcopy(cfg["ptt_hotkey"])
        self.hotkeyVar.set(self.pendingHotkey.get("label") or formatHotkeyLabel(self.pendingHotkey))

        for label, mId in self.modelEntries:
            if mId == cfg["model_id"]:
                self.modelVar.set(label)
                break

        for label, code in self.langEntries:
            if code == cfg["language"]:
                self.langVar.set(label)
                break

        for label, mode in self.modeEntries:
            if mode == cfg["transcript_mode"]:
                self.modeVar.set(label)
                break

        self._refreshDevices(cfg.get("audio_device_index"), cfg.get("audio_device_name", ""))
        self.minHoldVar.set(str(cfg.get("min_hold_sec", 0.25)))
        self.autoEnterVar.set(bool(cfg.get("auto_enter", False)))
        self.beepVar.set(bool(cfg.get("notify_beep", True)))
        self.badgeVar.set(bool(cfg.get("notify_badge", True)))
        self.statusVar.set("준비되었어요.")

    def show(self):
        # 설정 창을 화면 가운데에 띄우고 맨 앞으로 가져옴
        self.loadFromConfig(self.appController.getConfigSnapshot())
        self.win.update_idletasks()
        w = self.win.winfo_reqwidth()
        h = self.win.winfo_reqheight()
        posX = max(0, (self.win.winfo_screenwidth() - w) // 2)
        posY = max(0, (self.win.winfo_screenheight() - h) // 2)
        self.win.geometry(f"{w}x{h}+{posX}+{posY}")
        self.win.deiconify()
        self.win.lift()
        self.win.focus_force()

    def hide(self):
        # 녹화 중이면 취소한 뒤 설정 창을 숨김
        if self.isRecordingHotkey:
            self.appController.inputHook.cancelHotkeyRecord()
            self.isRecordingHotkey = False
            self.recordBtn.config(text="단축키 변경(녹화)")
        self.win.withdraw()

    def _onRecordClick(self):
        # 단축키 녹화 모드를 켜고 사용자 입력을 대기함
        if self.isSaving:
            return
        if self.isRecordingHotkey:
            self.appController.inputHook.cancelHotkeyRecord()
            self.isRecordingHotkey = False
            self.recordBtn.config(text="단축키 변경(녹화)")
            self.statusVar.set("단축키 녹화를 취소했어요.")
            return

        self.isRecordingHotkey = True
        self.recordBtn.config(text="입력 대기 중...")
        self.statusVar.set(
            "원하는 키(우측 Fn 포함)나 마우스 측면 버튼을 눌러 주세요. 반응이 없으면 하드웨어 미전송 키이므로 다른 키를 눌러 주세요. (Esc 취소)"
        )
        self.appController.inputHook.beginHotkeyRecord(
            lambda recorded: self.root.after(0, lambda: self._onHotkeyRecorded(recorded))
        )

    def _onHotkeyRecorded(self, recordedCfg):
        # 전역 후킹에서 캡처한 단축키를 UI에 반영함
        self.isRecordingHotkey = False
        self.recordBtn.config(text="단축키 변경(녹화)")
        if recordedCfg is None:
            self.statusVar.set("단축키 녹화를 취소했어요.")
            return
        self.pendingHotkey = recordedCfg
        self.hotkeyVar.set(recordedCfg["label"])
        self.statusVar.set(f"새 단축키가 감지되었어요: {recordedCfg['label']} ('저장 및 적용'을 눌러 확정해 주세요)")

    def _onSaveClick(self):
        # UI 입력값을 검증해 config.json에 저장하고 서버/후킹에 즉시 반영함
        if self.isSaving:
            return
        if self.isRecordingHotkey:
            self.appController.inputHook.cancelHotkeyRecord()
            self.isRecordingHotkey = False
            self.recordBtn.config(text="단축키 변경(녹화)")

        try:
            minHoldVal = float(self.minHoldVar.get())
        except ValueError:
            self.statusVar.set("최소 홀드 시간은 숫자로 입력해 주세요.")
            return

        selectedModelId = next(
            (mId for label, mId in self.modelEntries if label == self.modelVar.get()),
            self.appController.config["model_id"],
        )
        selectedLang = next(
            (code for label, code in self.langEntries if label == self.langVar.get()),
            "ko",
        )
        selectedMode = next(
            (mode for label, mode in self.modeEntries if label == self.modeVar.get()),
            "clean",
        )
        micIdx, micName = None, ""
        for label, idx, devName in self.deviceItems:
            if label == self.micVar.get():
                micIdx = idx
                micName = devName
                break

        try:
            newCfg = loadConfig()
        except Exception:
            newCfg = self.appController.getConfigSnapshot()
        if self.pendingHotkey is not None:
            newCfg["ptt_hotkey"] = copy.deepcopy(self.pendingHotkey)
        newCfg["model_id"] = selectedModelId
        newCfg["language"] = selectedLang
        newCfg["transcript_mode"] = selectedMode
        newCfg["audio_device_index"] = micIdx
        newCfg["audio_device_name"] = micName
        newCfg["min_hold_sec"] = minHoldVal
        newCfg["auto_enter"] = bool(self.autoEnterVar.get())
        newCfg["notify_beep"] = bool(self.beepVar.get())
        newCfg["notify_badge"] = bool(self.badgeVar.get())

        self.isSaving = True
        self.saveBtn.config(state="disabled")
        modelChanged = selectedModelId != self.appController.config["model_id"]
        self.statusVar.set("모델을 교체하며 저장 중이에요..." if modelChanged else "설정을 저장하고 적용하는 중이에요...")

        def applyWorker():
            ok, msg = self.appController.applyNewConfig(newCfg)
            self.root.after(0, lambda: self._onSaveFinished(ok, msg))

        threading.Thread(target=applyWorker, daemon=True).start()

    def _onSaveFinished(self, ok, msg):
        # 설정 반영 결과를 화면 상태 문구에 표시함
        self.isSaving = False
        self.saveBtn.config(state="normal")
        self.statusVar.set(msg)


def createTrayImage(isRecording=False):
    # 트레이 아이콘용 64x64 마이크 그림을 생성함 (녹음 중에는 빨간색, 대기 중에는 파란색)
    bgColor = (220, 38, 38, 255) if isRecording else (37, 99, 235, 255)
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse((4, 4, 60, 60), fill=bgColor)
    draw.rounded_rectangle((24, 15, 40, 38), radius=8, fill=(255, 255, 255, 255))
    draw.arc((18, 22, 46, 44), start=0, end=180, fill=(255, 255, 255, 255), width=3)
    draw.line((32, 44, 32, 51), fill=(255, 255, 255, 255), width=3)
    draw.line((24, 51, 40, 51), fill=(255, 255, 255, 255), width=3)
    return img


def isPortOpen(hostName, portNum, timeoutSec=0.4):
    # 로컬 추론 서버 포트가 열려 있는지 확인함
    try:
        with socket.create_connection((hostName, portNum), timeout=timeoutSec):
            return True
    except OSError:
        return False


def playBeep(kind):
    # 상태에 맞는 짧은 비프음을 비동기 스레드로 재생함
    freqMap = {
        "start": (880, 55),
        "stop": (660, 45),
        "done": (1046, 45),
        "error": (330, 120),
    }
    freq, durMs = freqMap.get(kind, (880, 45))

    def worker():
        try:
            winsound.Beep(freq, durMs)
        except Exception:
            pass

    threading.Thread(target=worker, daemon=True).start()


class VoicePttApp:
    # 전역 후킹, 마이크 녹음, 로컬 추론 서버 호출, 직접 텍스트 주입, 트레이 UI를 총괄함
    def __init__(self):
        self.mutexHandle = None
        self.configLock = threading.Lock()
        self.config = loadConfig()
        self.serverProc = None
        self.startedServerOurselves = False
        self.isSharedDaemon = False
        self.sharedDaemonScript = baseDir.parent / "stt_daemon" / "main.py"
        self.shutdownLock = threading.Lock()
        self.isShuttingDown = False

        self.recorder = AudioRecorder()
        self.transcribeQueue = queue.Queue()
        self.inputHook = GlobalInputHook(
            self.config["ptt_hotkey"],
            self._handlePttDown,
            self._handlePttUp,
        )

        self.root = None
        self.statusBadge = None
        self.settingsWin = None
        self.trayIcon = None
        self.idleTrayImg = None
        self.recTrayImg = None

    def getServerBaseUrl(self):
        # 현재 설정된 로컬 추론 서버 기본 URL을 반환함
        with self.configLock:
            return f"http://{self.config['server_host']}:{self.config['server_port']}"

    def getConfigSnapshot(self):
        # 스레드 안전하게 현재 설정 복사본을 반환함
        with self.configLock:
            return copy.deepcopy(self.config)

    def acquireSingleInstance(self):
        # Windows 뮤텍스로 중복 실행을 막음
        handle = kernel32Dll.CreateMutexW(None, False, mutexName)
        lastError = kernel32Dll.GetLastError()
        if lastError == 183:
            if handle:
                kernel32Dll.CloseHandle(handle)
            user32Dll.MessageBoxW(
                0,
                "VoicePTT가 이미 실행 중이에요. 작업 표시줄 트레이 아이콘을 확인해 주세요.",
                "VoicePTT",
                0x40,
            )
            return False
        self.mutexHandle = handle
        return True

    def releaseSingleInstance(self):
        # 종료 시 Windows 뮤텍스 핸들을 해제함
        if self.mutexHandle:
            try:
                kernel32Dll.ReleaseMutex(self.mutexHandle)
            except Exception:
                pass
            try:
                kernel32Dll.CloseHandle(self.mutexHandle)
            except Exception:
                pass
            self.mutexHandle = None

    def _fetchServerHealth(self):
        # 로컬 추론 서버 /health 상태를 조회함
        try:
            resp = requests.get(f"{self.getServerBaseUrl()}/health", timeout=1.5)
            if resp.status_code == 200:
                return resp.json()
        except Exception:
            pass
        return None

    def _startServerAndWaitWithSplash(self):
        # 서버가 떠 있지 않으면 공유 STT 데몬(없으면 기존 server.py)을 백그라운드로 실행하고 초기 모델 로딩 창을 표시함
        health = self._fetchServerHealth()
        if health is None:
            creationFlags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            if self.sharedDaemonScript.exists():
                clientLogger.info("공유 GPU STT 데몬(stt_daemon/main.py)을 백그라운드로 시작함")
                self.serverProc = subprocess.Popen(
                    [sys.executable, str(self.sharedDaemonScript)],
                    cwd=str(self.sharedDaemonScript.parent.parent),
                    creationflags=creationFlags,
                )
            else:
                serverScript = baseDir / "server.py"
                clientLogger.info("로컬 추론 서버(server.py)를 백그라운드로 시작함")
                self.serverProc = subprocess.Popen(
                    [sys.executable, str(serverScript)],
                    cwd=str(baseDir),
                    creationflags=creationFlags,
                )
            self.startedServerOurselves = True
        else:
            self.isSharedDaemon = health.get("daemonVersion") == "shared-v1"
            clientLogger.info(
                "이미 실행 중인 공유 STT 데몬에 연결함" if self.isSharedDaemon else "이미 실행 중인 로컬 추론 서버에 연결함"
            )

        splashWin = tk.Toplevel(self.root)
        splashWin.title("VoicePTT 시작 중")
        splashWin.resizable(False, False)
        splashWin.attributes("-topmost", True)

        winW, winH = 380, 128
        posX = max(0, (splashWin.winfo_screenwidth() - winW) // 2)
        posY = max(0, (splashWin.winfo_screenheight() - winH) // 2)
        splashWin.geometry(f"{winW}x{winH}+{posX}+{posY}")

        frame = ttk.Frame(splashWin, padding=18)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text="VoicePTT 준비 중...", font=("Malgun Gothic", 11, "bold")).pack(anchor="w")
        statusVar = tk.StringVar(value="로컬 GPU 추론 서버를 확인하고 있어요...")
        ttk.Label(frame, textvariable=statusVar, font=("Malgun Gothic", 9)).pack(anchor="w", pady=(6, 10))
        progBar = ttk.Progressbar(frame, mode="indeterminate", length=340)
        progBar.pack(fill="x")
        progBar.start(12)

        bootResult = {"ready": False, "error": ""}

        def onCancelSplash():
            bootResult["error"] = "CANCELLED"
            try:
                progBar.stop()
                splashWin.destroy()
            except Exception:
                pass

        splashWin.protocol("WM_DELETE_WINDOW", onCancelSplash)

        def pollLoop():
            if bootResult["error"] == "CANCELLED":
                return

            if self.serverProc is not None and self.serverProc.poll() is not None:
                bootResult["error"] = (
                    "로컬 GPU 추론 서버가 시작 중 종료되었어요. NVIDIA CUDA GPU가 사용 가능한지, "
                    "또는 D:\\VoiceSubtitleAI\\voice_ptt\\voice_ptt.log 내용을 확인해 주세요."
                )
                try:
                    progBar.stop()
                    splashWin.destroy()
                except Exception:
                    pass
                return

            healthData = self._fetchServerHealth()
            if healthData is not None:
                if healthData.get("daemonVersion") == "shared-v1":
                    self.isSharedDaemon = True
                statusStr = healthData.get("status", "loading")
                if healthData.get("ready"):
                    bootResult["ready"] = True
                    try:
                        progBar.stop()
                        splashWin.destroy()
                    except Exception:
                        pass
                    return
                if statusStr == "error":
                    bootResult["error"] = healthData.get("errorMessage") or "GPU 모델 로드에 실패했어요."
                    try:
                        progBar.stop()
                        splashWin.destroy()
                    except Exception:
                        pass
                    return
                loadMsg = healthData.get("loadingMessage")
                if loadMsg:
                    statusVar.set(loadMsg)

            splashWin.after(150, pollLoop)

        splashWin.after(100, pollLoop)
        self.root.wait_window(splashWin)

        if bootResult["ready"]:
            if self.isSharedDaemon:
                try:
                    requests.post(
                        f"{self.getServerBaseUrl()}/v1/clients/register",
                        json={"client_id": "voice_ptt", "pid": os.getpid()},
                        timeout=2.0,
                    )
                except Exception as exc:
                    clientLogger.warning(f"공유 STT 데몬 클라이언트 등록 실패: {exc}")
            return True

        if bootResult["error"] == "CANCELLED":
            clientLogger.info("사용자가 초기 로딩 창을 닫아 종료함")
            return False

        errText = bootResult["error"] or "로컬 추론 서버 준비가 완료되지 않았어요."
        clientLogger.error(errText)
        user32Dll.MessageBoxW(0, errText, "VoicePTT 오류", 0x10)
        return False

    def _uiShowBadge(self, text, colorHex, autoHideMs=0):
        # 설정이 켜져 있을 때만 메인 UI 스레드에서 상태 배지를 띄움
        cfg = self.getConfigSnapshot()
        if not cfg.get("notify_badge", True) or self.root is None or self.statusBadge is None:
            return
        self.root.after(0, lambda: self.statusBadge.showState(text, colorHex, autoHideMs))

    def _setTrayRecordingState(self, isRecording):
        # 트레이 아이콘 색상을 녹음/대기 상태에 맞게 바꿈
        if self.trayIcon is not None:
            try:
                self.trayIcon.icon = self.recTrayImg if isRecording else self.idleTrayImg
            except Exception:
                pass

    def _handlePttDown(self):
        # PTT 단축키를 누르는 순간 마이크 녹음을 시작함
        if self.isShuttingDown:
            return
        cfg = self.getConfigSnapshot()
        try:
            self.recorder.start(
                devIndex=cfg.get("audio_device_index"),
                devName=cfg.get("audio_device_name", ""),
            )
        except Exception as exc:
            clientLogger.error(f"녹음 시작 실패: {exc}")
            if cfg.get("notify_beep", True):
                playBeep("error")
            self._uiShowBadge("마이크 오류", "#f97316", 2500)
            return

        self._setTrayRecordingState(True)
        if cfg.get("notify_beep", True):
            playBeep("start")
        self._uiShowBadge("녹음 중...", "#ef4444", 0)

    def _handlePttUp(self):
        # PTT 단축키를 떼는 순간 최소 홀드 시간을 확인하고 음성 변환 큐에 넣음
        if self.isShuttingDown:
            return
        wavBytes, heldSec = self.recorder.stopAndGetWavBytes()
        self._setTrayRecordingState(False)

        cfg = self.getConfigSnapshot()
        minHoldSec = float(cfg.get("min_hold_sec", 0.25))

        if wavBytes is None or heldSec < minHoldSec:
            if self.root is not None and self.statusBadge is not None:
                self.root.after(0, self.statusBadge.hide)
            return

        if cfg.get("notify_beep", True):
            playBeep("stop")
        self._uiShowBadge("변환 중...", "#3b82f6", 0)
        self.transcribeQueue.put((wavBytes, cfg))

    def _transcribeWorker(self):
        # 녹음된 음성을 로컬 서버로 보내 텍스트를 받고 포커스된 창에 직접 주입함
        while not self.isShuttingDown:
            try:
                item = self.transcribeQueue.get(timeout=0.3)
            except queue.Empty:
                continue

            if item is None:
                break

            wavBytes, cfg = item
            try:
                baseUrl = self.getServerBaseUrl()
                reqParams = {
                    "language": cfg["language"],
                    "transcript_mode": cfg["transcript_mode"],
                    "format": "wav",
                }
                if self.isSharedDaemon:
                    reqParams["profile"] = "ptt"
                    reqParams["return_alignment"] = "false"
                    resp = requests.post(
                        f"{baseUrl}/v1/transcribe",
                        params=reqParams,
                        data=wavBytes,
                        headers={"Content-Type": "audio/wav"},
                        timeout=60,
                    )
                    if resp.status_code == 404:
                        resp = requests.post(
                            f"{baseUrl}/transcribe",
                            params=reqParams,
                            data=wavBytes,
                            headers={"Content-Type": "audio/wav"},
                            timeout=60,
                        )
                else:
                    resp = requests.post(
                        f"{baseUrl}/transcribe",
                        params=reqParams,
                        data=wavBytes,
                        headers={"Content-Type": "audio/wav"},
                        timeout=60,
                    )
                if resp.status_code != 200:
                    detail = ""
                    try:
                        detail = resp.json().get("detail", "")
                    except Exception:
                        detail = resp.text
                    raise RuntimeError(detail or f"추론 서버 오류 (HTTP {resp.status_code})")

                payload = resp.json()
                textVal = str(payload.get("text", "")).strip()
                if not textVal:
                    self._uiShowBadge("음성 없음", "#9ca3af", 1000)
                    continue

                injectText(
                    textVal,
                    keyReleaseDelayMs=cfg.get("key_release_delay_ms", 40),
                    charDelayMs=cfg.get("char_delay_ms", 1.5),
                    autoEnter=bool(cfg.get("auto_enter", False)),
                    clipboardFallback=bool(cfg.get("clipboard_fallback", False)),
                )
                if cfg.get("notify_beep", True):
                    playBeep("done")
                self._uiShowBadge("입력 완료", "#22c55e", 1200)
            except Exception as exc:
                clientLogger.error(f"음성 입력 처리 실패: {exc}")
                if cfg.get("notify_beep", True):
                    playBeep("error")
                self._uiShowBadge("오류 발생", "#f97316", 2500)

    def applyNewConfig(self, newCfg):
        # 새 설정을 config.json에 저장하고 전역 훅과 추론 서버에 즉시 적용함
        try:
            savedCfg = saveConfig(newCfg)
        except Exception as exc:
            return False, str(exc)

        with self.configLock:
            self.config = savedCfg

        self.inputHook.updateHotkey(savedCfg["ptt_hotkey"])

        try:
            resp = requests.post(
                f"{self.getServerBaseUrl()}/reload-config",
                json=savedCfg,
                timeout=120,
            )
            if resp.status_code != 200:
                detail = ""
                try:
                    detail = resp.json().get("detail", "")
                except Exception:
                    detail = resp.text
                return False, f"설정은 저장했으나 서버 반영에 실패했어요: {detail}"
        except Exception as exc:
            return False, f"설정은 저장했으나 추론 서버와 통신하지 못했어요: {exc}"

        return True, "설정을 저장하고 적용했어요."

    def _onTrayOpenSettings(self, iconObj, menuItem):
        # 트레이 메뉴에서 설정 창 열기를 실행함
        if self.root is not None and self.settingsWin is not None:
            self.root.after(0, self.settingsWin.show)

    def _onTrayCheckStatus(self, iconObj, menuItem):
        # 트레이 메뉴에서 현재 서버/GPU/단축키 상태를 알림 창으로 보여 줌
        def worker():
            cfg = self.getConfigSnapshot()
            health = self._fetchServerHealth()
            hotkeyText = cfg["ptt_hotkey"].get("label") or formatHotkeyLabel(cfg["ptt_hotkey"])
            if health and health.get("ready"):
                msg = (
                    f"상태: 정상 준비 완료\n"
                    f"장치: {health.get('gpuName', 'NVIDIA GPU')}\n"
                    f"모델: {health.get('modelId')}\n"
                    f"VRAM 사용: {health.get('vramAllocatedMb', 0):.1f} MB\n"
                    f"현재 단축키: {hotkeyText}"
                )
            elif health:
                msg = f"상태: {health.get('loadingMessage', '준비 중')}\n현재 단축키: {hotkeyText}"
            else:
                msg = f"추론 서버에 연결할 수 없어요.\n현재 단축키: {hotkeyText}"
            user32Dll.MessageBoxW(0, msg, "VoicePTT 상태", 0x40)

        threading.Thread(target=worker, daemon=True).start()

    def _onTrayExit(self, iconObj, menuItem):
        # 트레이 메뉴에서 종료를 선택하면 전체 정리 종료를 실행함
        threading.Thread(target=self.shutdownAll, daemon=True).start()

    def shutdownAll(self):
        # 전역 훅, 녹음, 추론 서버(VRAM 해제), 트레이, 뮤텍스를 모두 정리하고 완전히 종료함
        with self.shutdownLock:
            if self.isShuttingDown:
                return
            self.isShuttingDown = True

        clientLogger.info("VoicePTT 전체 종료 절차를 시작함")
        try:
            self.inputHook.stop()
        except Exception:
            pass

        try:
            self.recorder.abort()
        except Exception:
            pass

        try:
            self.transcribeQueue.put(None)
        except Exception:
            pass

        if self.isSharedDaemon:
            try:
                requests.post(
                    f"{self.getServerBaseUrl()}/v1/clients/unregister",
                    json={"client_id": "voice_ptt", "pid": os.getpid()},
                    timeout=2.0,
                )
            except Exception:
                pass
        else:
            try:
                requests.post(f"{self.getServerBaseUrl()}/shutdown", timeout=2.5)
            except Exception:
                pass

            if self.serverProc is not None:
                try:
                    self.serverProc.wait(timeout=4.0)
                except Exception:
                    try:
                        self.serverProc.terminate()
                        self.serverProc.wait(timeout=1.5)
                    except Exception:
                        try:
                            self.serverProc.kill()
                        except Exception:
                            pass

        if self.trayIcon is not None:
            try:
                self.trayIcon.stop()
            except Exception:
                pass

        if self.root is not None:
            try:
                self.root.after(0, self.root.quit)
            except Exception:
                pass

        self.releaseSingleInstance()
        clientLogger.info("VoicePTT가 완전히 종료됨")
        for handler in clientLogger.handlers:
            try:
                handler.flush()
            except Exception:
                pass
        os._exit(0)

    def run(self):
        # 클라이언트 초기화부터 서버 대기, 전역 훅, 트레이 상주까지 순서대로 실행함
        if not self.acquireSingleInstance():
            sys.exit(0)

        self.root = tk.Tk()
        self.root.withdraw()

        if not self._startServerAndWaitWithSplash():
            self.shutdownAll()
            return

        self.statusBadge = StatusBadge(self.root)
        self.settingsWin = SettingsWindow(self.root, self)

        try:
            self.inputHook.start()
        except Exception as exc:
            errText = str(exc)
            clientLogger.error(errText)
            user32Dll.MessageBoxW(0, errText, "VoicePTT 오류", 0x10)
            self.shutdownAll()
            return

        workerThread = threading.Thread(target=self._transcribeWorker, daemon=True)
        workerThread.start()

        self.idleTrayImg = createTrayImage(isRecording=False)
        self.recTrayImg = createTrayImage(isRecording=True)
        trayMenu = pystray.Menu(
            pystray.MenuItem("설정 열기", self._onTrayOpenSettings, default=True),
            pystray.MenuItem("상태 확인", self._onTrayCheckStatus),
            pystray.MenuItem("종료", self._onTrayExit),
        )
        self.trayIcon = pystray.Icon(
            "VoicePTT",
            self.idleTrayImg,
            "VoicePTT (전역 음성 입력)",
            trayMenu,
        )
        threading.Thread(target=self.trayIcon.run, daemon=True).start()

        clientLogger.info(
            f"VoicePTT 준비 완료 (단축키={self.config['ptt_hotkey'].get('label')}, 모델={self.config['model_id']})"
        )
        self.root.mainloop()
        self.shutdownAll()


def main():
    appInstance = VoicePttApp()
    appInstance.run()


if __name__ == "__main__":
    main()
