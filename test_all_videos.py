import os
import sys
import time
import app

client = app.app.test_client()
client.post('/login', data={'password': 'admin123'})

for vfile, label in [("Combined_Violation.mp4", "Cam 2 - Combined"), ("Wrong_Way_Violation.mp4", "Cam 3 - Wrong Way")]:
    print(f"\n--- Testing {vfile} ---")
    res = client.post('/camera/add', json={'source': vfile, 'label': label})
    cam_id = res.get_json()['cam_id']
    stream = client.get(f'/video_feed/{cam_id}')
    count = 0
    for chunk in stream.response:
        if b'Content-Type: image/jpeg' in chunk:
            count += 1
        if count >= 60:
            break
    time.sleep(2.0)
    print(f"Finished {vfile}, processed {count} frames.")

print("\n--- Summary of All Generated Violations ---")
conn = app._get_conn()
c = conn.cursor()
c.execute("SELECT id, video, violation, plate, fine, challan, screenshot FROM violations ORDER BY id DESC LIMIT 5")
for r in c.fetchall():
    print(" ", r)
conn.close()

print("\nChallans list:", os.listdir(app.CHALLAN_DIR))
print("Screenshots list:", os.listdir(app.SCREENSHOT_DIR))
