
src = open('AbajaProject/tools/abaja_drive.py', encoding='utf-8').read()

# 1. Add serial import
if 'import serial' not in src:
    src = src.replace(
        'import cv2\n',
        'import cv2\n\ntry:\n    import serial as _serial\n    SERIAL_AVAILABLE = True\nexcept ImportError:\n    SERIAL_AVAILABLE = False\n'
    )

# 2. Add CAN init before main loop
CAN_INIT = '''    # CAN / Serial output
    can_ser = None
    if opt.can_port and SERIAL_AVAILABLE:
        try:
            can_ser = _serial.Serial(opt.can_port, opt.can_baud, timeout=0.01)
            print("[aBAJA] CAN connected: " + opt.can_port)
        except Exception as e:
            print("[aBAJA] CAN failed: " + str(e))
    elif opt.can_port and not SERIAL_AVAILABLE:
        print("[aBAJA] pyserial not installed. pip install pyserial")

'''
if 'can_ser = None' not in src:
    src = src.replace(
        '    while True:\n        t0 = time.time()',
        CAN_INIT + '    while True:\n        t0 = time.time()'
    )

# 3. Add CAN send after Pure Pursuit computation
CAN_SEND = '''        # CAN / Serial send — format: STEER:<angle>\\n
        if can_ser and pp:
            try:
                msg = f"STEER:{pp['delta_deg']:.2f},OFFSET:{pp['lateral_m']:.3f},DIR:{pp['direction']}\\n"
                can_ser.write(msg.encode())
            except Exception:
                pass
'''
if 'can_ser.write' not in src:
    src = src.replace(
        '        # CSV log\n',
        CAN_SEND + '        # CSV log\n'
    )

# 4. Add CLI args for CAN
if '--can-port' not in src:
    src = src.replace(
        '    ap.add_argument("--save-output",   action="store_true")',
        '    ap.add_argument("--save-output",   action="store_true")\n    ap.add_argument("--can-port",      type=str,   default="",\n                    help="Serial port for CAN output e.g. COM3 or /dev/ttyUSB0")\n    ap.add_argument("--can-baud",      type=int,   default=115200,\n                    help="Serial baud rate (default 115200)")'
    )

open('AbajaProject/tools/abaja_drive.py', 'w', encoding='utf-8').write(src)
print("Done")
