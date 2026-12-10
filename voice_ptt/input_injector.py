import ctypes
import struct
import time

# 외부 입력 후킹이 자체 주입 키를 다시 가로채지 않도록 식별자 상수를 둠
injectedExtraInfo = 0x56505454

inputMouse = 0
inputKeyboard = 1
inputHardware = 2

keyEventExtended = 0x0001
keyEventKeyUp = 0x0002
keyEventUnicode = 0x0004

vkShift = 0x10
vkControl = 0x11
vkMenu = 0x12
vkReturn = 0x0D
vkLShift = 0xA0
vkRShift = 0xA1
vkLControl = 0xA2
vkRControl = 0xA3
vkLMenu = 0xA4
vkRMenu = 0xA5
vkLWin = 0x5B
vkRWin = 0x5C
vkKeyV = 0x56

cfUnicodeText = 13
gmemMoveable = 0x0002

ulongPtrType = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class MouseInput(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ulongPtrType),
    ]


class KeybdInput(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.c_ushort),
        ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ulongPtrType),
    ]


class HardwareInput(ctypes.Structure):
    _fields_ = [
        ("uMsg", ctypes.c_ulong),
        ("wParamL", ctypes.c_ushort),
        ("wParamH", ctypes.c_ushort),
    ]


class InputUnion(ctypes.Union):
    _fields_ = [
        ("mi", MouseInput),
        ("ki", KeybdInput),
        ("hi", HardwareInput),
    ]


class WinInput(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_ulong),
        ("union", InputUnion),
    ]


user32Dll = ctypes.WinDLL("user32", use_last_error=True)
kernel32Dll = ctypes.WinDLL("kernel32", use_last_error=True)

user32Dll.SendInput.argtypes = (ctypes.c_uint, ctypes.POINTER(WinInput), ctypes.c_int)
user32Dll.SendInput.restype = ctypes.c_uint
user32Dll.GetAsyncKeyState.argtypes = (ctypes.c_int,)
user32Dll.GetAsyncKeyState.restype = ctypes.c_short

user32Dll.OpenClipboard.argtypes = (ctypes.c_void_p,)
user32Dll.OpenClipboard.restype = ctypes.c_bool
user32Dll.CloseClipboard.argtypes = ()
user32Dll.CloseClipboard.restype = ctypes.c_bool
user32Dll.EmptyClipboard.argtypes = ()
user32Dll.EmptyClipboard.restype = ctypes.c_bool
user32Dll.IsClipboardFormatAvailable.argtypes = (ctypes.c_uint,)
user32Dll.IsClipboardFormatAvailable.restype = ctypes.c_bool
user32Dll.GetClipboardData.argtypes = (ctypes.c_uint,)
user32Dll.GetClipboardData.restype = ctypes.c_void_p
user32Dll.SetClipboardData.argtypes = (ctypes.c_uint, ctypes.c_void_p)
user32Dll.SetClipboardData.restype = ctypes.c_void_p

kernel32Dll.GlobalAlloc.argtypes = (ctypes.c_uint, ctypes.c_size_t)
kernel32Dll.GlobalAlloc.restype = ctypes.c_void_p
kernel32Dll.GlobalLock.argtypes = (ctypes.c_void_p,)
kernel32Dll.GlobalLock.restype = ctypes.c_void_p
kernel32Dll.GlobalUnlock.argtypes = (ctypes.c_void_p,)
kernel32Dll.GlobalUnlock.restype = ctypes.c_bool
kernel32Dll.GlobalFree.argtypes = (ctypes.c_void_p,)
kernel32Dll.GlobalFree.restype = ctypes.c_void_p


def _buildKeyInput(vkCode=0, scanCode=0, flags=0):
    # 단일 키보드 INPUT 구조체를 조립함
    item = WinInput()
    item.type = inputKeyboard
    item.union.ki = KeybdInput(
        wVk=vkCode,
        wScan=scanCode,
        dwFlags=flags,
        time=0,
        dwExtraInfo=injectedExtraInfo,
    )
    return item


def _sendInputArray(inputList):
    # INPUT 구조체 목록을 Win32 SendInput으로 전송하고 차단 시 한국어 오류를 발생시킴
    if not inputList:
        return
    count = len(inputList)
    arrType = WinInput * count
    cArray = arrType(*inputList)
    ctypes.set_last_error(0)
    sentCount = user32Dll.SendInput(count, cArray, ctypes.sizeof(WinInput))
    if sentCount != count:
        errCode = ctypes.get_last_error()
        raise RuntimeError(
            f"Win32 SendInput 직접 입력이 차단되었거나 실패했어요 (전송 {sentCount}/{count}, 오류 코드={errCode}). "
            "대상 앱이 관리자 권한으로 실행 중이면 일반 권한 앱에서 입력을 보낼 수 없어요. "
            "필요 시 설정 파일의 clipboard_fallback 옵션을 켜 주세요."
        )


def releaseModifierKeys():
    # 단축키 간섭을 막기 위해 눌려 있는 Alt·Ctrl·Shift·Win 키를 먼저 뗌
    modifierSpecs = [
        (vkLShift, False),
        (vkRShift, True),
        (vkLControl, False),
        (vkRControl, True),
        (vkLMenu, False),
        (vkRMenu, True),
        (vkLWin, True),
        (vkRWin, True),
        (vkShift, False),
        (vkControl, False),
        (vkMenu, False),
    ]
    releaseEvents = []
    for vkCode, isExtended in modifierSpecs:
        if user32Dll.GetAsyncKeyState(vkCode) & 0x8000:
            flags = keyEventKeyUp | (keyEventExtended if isExtended else 0)
            releaseEvents.append(_buildKeyInput(vkCode=vkCode, flags=flags))

    if releaseEvents:
        _sendInputArray(releaseEvents)
        time.sleep(0.005)


def sendShiftEnter():
    # 본문 안의 줄바꿈이 바로 전송되지 않도록 Shift+Enter 조합을 보냄
    _sendInputArray(
        [
            _buildKeyInput(vkCode=vkLShift, flags=0),
            _buildKeyInput(vkCode=vkReturn, flags=0),
            _buildKeyInput(vkCode=vkReturn, flags=keyEventKeyUp),
            _buildKeyInput(vkCode=vkLShift, flags=keyEventKeyUp),
        ]
    )


def sendEnterKey():
    # 전체 텍스트 입력 완료 후 자동 전송용 Enter 키를 보냄
    _sendInputArray(
        [
            _buildKeyInput(vkCode=vkReturn, flags=0),
            _buildKeyInput(vkCode=vkReturn, flags=keyEventKeyUp),
        ]
    )


def sendUnicodeChar(ch):
    # 단일 문자를 UTF-16LE 코드 유닛(서로게이트 페어 포함)으로 바꿔 KEYEVENTF_UNICODE로 주입함
    utf16Bytes = ch.encode("utf-16-le")
    unitCount = len(utf16Bytes) // 2
    codeUnits = struct.unpack("<" + "H" * unitCount, utf16Bytes)

    events = []
    for unitVal in codeUnits:
        events.append(_buildKeyInput(vkCode=0, scanCode=unitVal, flags=keyEventUnicode))
        events.append(_buildKeyInput(vkCode=0, scanCode=unitVal, flags=keyEventUnicode | keyEventKeyUp))
    _sendInputArray(events)


def _openClipboardRetry(maxRetries=6):
    # 다른 앱이 클립보드를 잠깐 점유 중일 때 짧은 재시도로 안전하게 엶
    for _ in range(maxRetries):
        if user32Dll.OpenClipboard(None):
            return True
        time.sleep(0.015)
    return False


def readClipboardText():
    # 클립보드의 기존 유니코드 텍스트 존재 여부와 문자열을 백업용으로 읽음
    if not user32Dll.IsClipboardFormatAvailable(cfUnicodeText):
        return False, ""
    if not _openClipboardRetry():
        return False, ""
    try:
        handle = user32Dll.GetClipboardData(cfUnicodeText)
        if not handle:
            return False, ""
        ptr = kernel32Dll.GlobalLock(handle)
        if not ptr:
            return False, ""
        try:
            textVal = ctypes.wstring_at(ptr)
            return True, textVal
        finally:
            kernel32Dll.GlobalUnlock(handle)
    finally:
        user32Dll.CloseClipboard()


def writeClipboardText(text):
    # 유니코드 문자열을 Win32 클립보드에 기록함
    if not _openClipboardRetry():
        raise RuntimeError("클립보드를 열지 못해 대체 붙여넣기를 실행할 수 없어요.")
    hMem = None
    try:
        user32Dll.EmptyClipboard()
        encoded = (text + "\0").encode("utf-16-le")
        hMem = kernel32Dll.GlobalAlloc(gmemMoveable, len(encoded))
        if not hMem:
            raise RuntimeError("클립보드용 메모리를 할당하지 못했어요.")
        ptr = kernel32Dll.GlobalLock(hMem)
        if not ptr:
            raise RuntimeError("클립보드용 메모리를 잠그지 못했어요.")
        try:
            ctypes.memmove(ptr, encoded, len(encoded))
        finally:
            kernel32Dll.GlobalUnlock(hMem)
        if not user32Dll.SetClipboardData(cfUnicodeText, hMem):
            raise RuntimeError("클립보드에 텍스트를 설정하지 못했어요.")
        hMem = None
    finally:
        if hMem:
            kernel32Dll.GlobalFree(hMem)
        user32Dll.CloseClipboard()


def clearClipboard():
    # 원래 클립보드가 비어 있던 경우 복원 시 클립보드를 비움
    if not _openClipboardRetry():
        return
    try:
        user32Dll.EmptyClipboard()
    finally:
        user32Dll.CloseClipboard()


def injectViaClipboardFallback(text):
    # 보안 프로그램 등으로 SendInput이 막힐 때만 기존 클립보드를 백업·복원하며 Ctrl+V로 입력함
    hadPrevText, prevText = readClipboardText()
    try:
        writeClipboardText(text)
        time.sleep(0.02)
        _sendInputArray(
            [
                _buildKeyInput(vkCode=vkLControl, flags=0),
                _buildKeyInput(vkCode=vkKeyV, flags=0),
                _buildKeyInput(vkCode=vkKeyV, flags=keyEventKeyUp),
                _buildKeyInput(vkCode=vkLControl, flags=keyEventKeyUp),
            ]
        )
        time.sleep(0.08)
    finally:
        try:
            if hadPrevText:
                writeClipboardText(prevText)
            else:
                clearClipboard()
        except Exception:
            pass


def injectText(
    text,
    keyReleaseDelayMs=40,
    charDelayMs=1.5,
    autoEnter=False,
    clipboardFallback=False,
):
    # 현재 포커스된 입력창에 클립보드 미사용(SendInput)을 기본으로 텍스트를 직접 입력함
    if not text:
        return {"injected": False, "method": "none", "chars": 0}

    normalizedText = str(text).replace("\r\n", "\n").replace("\r", "\n")

    if keyReleaseDelayMs > 0:
        time.sleep(float(keyReleaseDelayMs) / 1000.0)

    releaseModifierKeys()

    if clipboardFallback:
        injectViaClipboardFallback(normalizedText)
        methodUsed = "clipboard_fallback"
    else:
        delaySec = max(0.0, float(charDelayMs) / 1000.0)
        for ch in normalizedText:
            if ch == "\n":
                sendShiftEnter()
            else:
                sendUnicodeChar(ch)
            if delaySec > 0.0:
                time.sleep(delaySec)
        methodUsed = "sendinput"

    if autoEnter:
        time.sleep(0.015)
        sendEnterKey()

    return {
        "injected": True,
        "method": methodUsed,
        "chars": len(normalizedText),
    }
