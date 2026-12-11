"""Generate model_data.h from the identical INT8 TFLite file used by every device."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
blob=(root/'models/model_int8.tflite').read_bytes()
if len(blob)<8 or blob[4:8]!=b'TFL3': raise ValueError('Not a TFLite flatbuffer')
lines=['#pragma once','#include <stdint.h>','#include <stddef.h>','alignas(16) static const unsigned char g_model[] = {']
for i in range(0,len(blob),12): lines.append('  '+', '.join(f'0x{x:02x}' for x in blob[i:i+12])+',')
lines+=['};',f'static const size_t g_model_len = {len(blob)};',f'static const char g_model_sha256[] = "{hashlib.sha256(blob).hexdigest()}";']
header=root/'arduino/ESP32_Inference/model_data.h'; header.write_text('\n'.join(lines)+'\n'); print('Wrote',header,len(blob),'bytes')
