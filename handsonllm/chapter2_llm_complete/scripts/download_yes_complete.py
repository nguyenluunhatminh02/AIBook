from __future__ import annotations
import argparse, csv, urllib.request
from pathlib import Path
BASE = "https://storage.googleapis.com/maps-premium/dataset/yes_complete/"

def fetch(url: str) -> list[str]:
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read().decode("utf-8").splitlines()

def main():
    parser=argparse.ArgumentParser(description="Download the Yes Complete playlist/song metadata used by the official Chapter 2 notebook.")
    parser.add_argument('--output-dir', default='data/yes_complete')
    args=parser.parse_args()
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    playlist_lines=fetch(BASE+'train.txt')[2:]
    playlists=[line.strip().split() for line in playlist_lines if len(line.strip().split())>1]
    song_lines=fetch(BASE+'song_hash.txt')
    metadata=[]
    for line in song_lines:
        parts=line.rstrip('\n').split('\t')
        if len(parts)>=3: metadata.append(parts[:3])
    with (out/'playlists.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f); writer.writerow(['playlist_id','song_ids'])
        for i,playlist in enumerate(playlists,1): writer.writerow([f'p{i}', ' '.join(playlist)])
    with (out/'songs.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f); writer.writerow(['song_id','title','artist']); writer.writerows(metadata)
    print(f'Saved {len(playlists)} playlists and {len(metadata)} song metadata rows to {out.resolve()}')

if __name__=='__main__': main()
