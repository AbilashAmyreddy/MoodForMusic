import os
import time

import pandas as pd
import spotipy
from spotipy.oauth2 import SpotifyClientCredentials

from emotion_player.config import EMOTION_LABELS, MUSIC_CSVS


def get_spotify_client():
    client_id = os.getenv("SPOTIFY_CLIENT_ID")
    client_secret = os.getenv("SPOTIFY_CLIENT_SECRET")

    if not client_id or not client_secret:
        raise RuntimeError(
            "Missing Spotify credentials. Set SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET as environment variables."
        )

    auth_manager = SpotifyClientCredentials(client_id=client_id, client_secret=client_secret)
    return spotipy.Spotify(auth_manager=auth_manager)


music_dist = {
    0: "0l9dAmBrUJLylii66JOsHB",
    1: "0deORnapZgrxFY4nsKr9JA",
    2: "4kvSlabrnfRCQWfN0MgtgA",
    3: "1n6cpWo9ant4WguEo91KZh",
    4: "37i9dQZEVXbMDoHDwVN2tF",
}


def getTrackIDs(playlist_id):
    sp = get_spotify_client()
    track_ids = []
    playlist = sp.playlist_tracks(playlist_id)
    for item in playlist['items']:
        track = item['track']
        if track is not None:
            track_ids.append(track['id'])
    return track_ids


def getTrackFeatures(track_id):
    sp = get_spotify_client()
    track_info = sp.track(track_id)
    name = track_info['name']
    album = track_info['album']['name']
    artist = track_info['album']['artists'][0]['name']
    return [name, album, artist]


def search_best_result_for_emotion(emotion_name):
    sp = get_spotify_client()
    query = f"{emotion_name} songs"
    results = sp.search(q=query, type="track,playlist", limit=5)

    playlists = results.get("playlists", {}).get("items", [])
    if playlists:
        playlist = playlists[0]
        return {
            "type": "playlist",
            "name": playlist.get("name", query),
            "artist": playlist.get("owner", {}).get("display_name", "Spotify"),
            "url": playlist.get("external_urls", {}).get("spotify"),
        }

    tracks = results.get("tracks", {}).get("items", [])
    if tracks:
        track = tracks[0]
        artists = track.get("artists", [])
        artist_name = artists[0].get("name", "Spotify") if artists else "Spotify"
        return {
            "type": "track",
            "name": track.get("name", query),
            "artist": artist_name,
            "url": track.get("external_urls", {}).get("spotify"),
        }

    return None


def search_playlist_for_emotion(emotion_name):
    sp = get_spotify_client()
    query = f"{emotion_name} songs"
    results = sp.search(q=query, type="playlist", limit=1)
    playlists = results.get("playlists", {}).get("items", [])

    if not playlists:
        return None

    playlist = playlists[0]
    return {
        "type": "playlist",
        "name": playlist.get("name", query),
        "artist": playlist.get("owner", {}).get("display_name", "Spotify"),
        "url": playlist.get("external_urls", {}).get("spotify"),
    }


def playlist_tracks_to_dataframe(playlist_id, limit=15):
    sp = get_spotify_client()
    playlist = sp.playlist_tracks(playlist_id)
    track_list = []

    for item in playlist.get("items", [])[:limit]:
        track = item.get("track")
        if track is None:
            continue

        album = track.get("album", {})
        artists = track.get("artists", [])
        artist_name = artists[0].get("name", "Spotify") if artists else "Spotify"
        track_list.append([
            track.get("name", "Unknown"),
            album.get("name", "Unknown"),
            artist_name,
        ])

    return pd.DataFrame(track_list, columns=["Name", "Album", "Artist"])


def update_all_playlists():
    print("Starting to fetch playlists from Spotify...")

    os.makedirs('songs', exist_ok=True)

    for emotion_id, emotion_name in EMOTION_LABELS.items():
        playlist_id = music_dist[emotion_id]
        print(f"Fetching songs for emotion: {emotion_name}...")

        track_ids = getTrackIDs(playlist_id)
        track_list = []

        for track_id in track_ids:
            time.sleep(0.3)
            track_data = getTrackFeatures(track_id)
            track_list.append(track_data)

        df = pd.DataFrame(track_list, columns=['Name', 'Album', 'Artist'])
        file_path = MUSIC_CSVS[emotion_id]
        df.to_csv(file_path, index=False)
        print(f"--> Saved {file_path}")

    print("All CSVs generated successfully!")
