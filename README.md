# Music Visualizer Video

Python-based music visualizer video generator.

## Folder structure

- `assets/` : Poppins SemiBold font and license notice
- `configs/` : player UI and particle event settings (JSON)
- `scripts/` : main Python scripts
  - `analyze_audio.py` : analyzes the audio track
  - `make_plate.py` : creates the background plate
  - `render_video.py` : renders the final video

## Usage

1. Install Python 3 and the required libraries
2. Run `python scripts/analyze_audio.py` to analyze the audio
3. Run `python scripts/make_plate.py` to create the background
4. Run `python scripts/render_video.py` to render the video
