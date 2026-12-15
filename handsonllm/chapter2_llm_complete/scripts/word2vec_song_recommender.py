from __future__ import annotations
import argparse, sys
from pathlib import Path
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / 'src'))
import pandas as pd
from chapter2_tools import train_playlist_word2vec, recommend_songs

def main():
    p=argparse.ArgumentParser(description='Train Word2Vec on playlist sequences and recommend related songs')
    p.add_argument('--song-id',default='s001')
    p.add_argument('--topn',type=int,default=5)
    p.add_argument('--output-dir',default='outputs')
    p.add_argument('--real-data',action='store_true',help='Use data/yes_complete downloaded by download_yes_complete.py')
    args=p.parse_args(); root=Path(__file__).resolve().parents[1]
    if args.real_data:
        real_dir=root/'data/yes_complete'
        if not (real_dir/'playlists.csv').exists():
            raise SystemExit('Run: python scripts/download_yes_complete.py first')
        from gensim.models import Word2Vec
        playlists_df=pd.read_csv(real_dir/'playlists.csv')
        sentences=[str(s).split() for s in playlists_df['song_ids']]
        model=Word2Vec(sentences,vector_size=32,window=20,negative=50,min_count=1,workers=4,sg=1,seed=42)
        playlists=playlists_df
        meta=pd.read_csv(real_dir/'songs.csv')
    else:
        model, playlists=train_playlist_word2vec(root/'data')
        meta=pd.read_csv(root/'data/song_metadata.csv')
    result=recommend_songs(args.song_id,model,meta,args.topn)
    out=Path(args.output_dir); out.mkdir(parents=True,exist_ok=True)
    result.to_csv(out/'song_recommendations.csv',index=False)
    model.save(str(out/'playlist_word2vec.model'))
    print('Training playlists:',len(playlists))
    print('Vocabulary:',len(model.wv))
    print('\nRecommendations for',args.song_id)
    print(result.to_string(index=False))
    print('\nSaved model and recommendations to',out.resolve())
if __name__=='__main__': main()
