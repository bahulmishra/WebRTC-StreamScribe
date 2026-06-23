import asyncio
import json
import sqlite3
import websockets

async def test():
    conn = sqlite3.connect('server/session_data.sqlite')
    row = conn.execute('SELECT session_id FROM sessions ORDER BY started_at DESC LIMIT 1').fetchone()
    conn.close()
    
    session_id = row[0]
    print('Session:', session_id)
    
    async with websockets.connect('ws://localhost:8000/captions') as ws:
        await ws.send(json.dumps({'session_id': session_id}))
        print('Sent auth')
        while True:
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=2.0)
                print('Recv:', msg[:100])
            except asyncio.TimeoutError:
                print('Timeout waiting for message')
                break

asyncio.run(test())
