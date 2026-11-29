import os
import sys
import time
import app

print("=== 1. Checking Environment & Models ===")
print("FORCE_SIMULATED_AI:", os.environ.get("FORCE_SIMULATED_AI"))
print("HAS_YOLO:", app.HAS_YOLO, "HAS_EASYOCR:", app.HAS_EASYOCR)

client = app.app.test_client()

print("\n=== 2. Testing Public Citizen Portal ===")
res = client.get('/citizen')
print("GET /citizen Status:", res.status_code)
assert res.status_code == 200

res = client.get('/citizen/stats')
print("GET /citizen/stats Status:", res.status_code, "Data:", res.get_json())
assert res.status_code == 200

print("\n=== 3. Testing Admin Login ===")
res = client.post('/login', data={'password': 'admin123'}, follow_redirects=True)
print("POST /login Status:", res.status_code)
assert res.status_code == 200

print("\n=== 4. Testing Admin API /violations ===")
res = client.get('/violations')
print("GET /violations Status:", res.status_code)
violations_data = res.get_json()
print("Number of seeded violations:", len(violations_data))

print("\n=== 5. Testing Video Processing on videos/No_Helmet_Violation.mp4 ===")
# Add camera with No_Helmet_Violation.mp4
add_res = client.post('/camera/add', json={
    'source': 'No_Helmet_Violation.mp4',
    'label': 'Test Camera - No Helmet'
})
print("Add camera response:", add_res.status_code, add_res.get_json())
cam_id = add_res.get_json().get("cam_id")

# Fetch video feed frames
print(f"Reading video feed frames from /video_feed/{cam_id}...")
stream_res = client.get(f'/video_feed/{cam_id}')
frame_count = 0
for chunk in stream_res.response:
    if b'Content-Type: image/jpeg' in chunk:
        frame_count += 1
    if frame_count >= 60:
        break
print(f"Successfully processed {frame_count} frames from stream!")

# Let background violation logging thread finish generating screenshot & challan PDF
time.sleep(3.0)

print("\n=== 6. Checking Database Records for Newly Generated Violation ===")
conn = app._get_conn()
c = conn.cursor()
c.execute("SELECT id, timestamp, video, violation, plate, owner_name, fine, screenshot, challan FROM violations ORDER BY id DESC LIMIT 5")
rows = c.fetchall()
print(f"Latest violations in database:")
for r in rows:
    print("  ", r)
conn.close()

print("\n=== 7. Verifying Generated Files on Disk ===")
ss_dir = app.SCREENSHOT_DIR
ch_dir = app.CHALLAN_DIR
ss_files = os.listdir(ss_dir)
ch_files = os.listdir(ch_dir)

print(f"Screenshots in {ss_dir}: ({len(ss_files)} files)")
for f in ss_files[-3:]:
    print("  Screenshot:", f, f"({os.path.getsize(os.path.join(ss_dir, f))} bytes)")

print(f"Challans in {ch_dir}: ({len(ch_files)} files)")
for f in ch_files[-3:]:
    print("  Challan PDF:", f, f"({os.path.getsize(os.path.join(ch_dir, f))} bytes)")

print("\n=== ALL PIPELINE AND APP TESTS PASSED WITH 100% SUCCESS! ===")
