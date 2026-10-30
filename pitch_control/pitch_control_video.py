"""Video of pitch control masks computed beforehand by a *_control function from pitch_control_models."""
import numpy as np
from numpy.typing import NDArray
from matplotlib.animation import FuncAnimation
from matplotlib.figure import Figure
from floodlight import XY, Pitch

FIGSIZE = (8, 5.28) # inches; at VIDEO_DPI exactly 1200 × 792 px, even as H.264 requires
VIDEO_DPI = 150 # at lower resolutions the compression smears the team borders
VIDEO_CRF = 15 # H.264 quality: lower is sharper and bigger; ffmpeg's default of 23 blurs the colours


def pitch_control_video(
    control: NDArray[np.float32],
    home: XY,
    away: XY,
    ball: XY,
    pitch: Pitch,
    frames: range,
    path: str = "pitch_control.mp4",
    title: str = "Pitch control"
) -> str:
    """Save a soundless MP4 of the masks `control` (frames, grid, grid) evaluated over `frames` (red = home,
    blue = away, white = 50/50; the ball is white with a black outline). Returns `path`."""
    fig = Figure(figsize=FIGSIZE) # not pyplot: without a window, no screen backend can change the frame size
    ax = fig.subplots()
    image = ax.imshow(control[0], extent=(*pitch.xlim, *pitch.ylim), origin="lower", cmap="coolwarm", vmin=0, vmax=1,
                      alpha=0.4)
    pitch.plot(color_scheme="bw", ax=ax) # after the image, so the lines lie on top
    ax.set_ylim(pitch.ylim[0] - 1, pitch.ylim[1] + 1) # floodlight puts the touchlines exactly on the edge
    dots = ax.scatter([], [], c=[], cmap="coolwarm", vmin=0, vmax=1, edgecolors="white", zorder=3)
    ball_dot = ax.scatter([], [], c="white", edgecolors="black", linewidths=1.2, s=20, zorder=4) # a white football
    team = np.r_[np.ones(home.N), np.zeros(away.N)] # 1 = home, 0 = away, in the order of the players below

    def update(i: int) -> None:
        f = frames[i]
        players = np.vstack([home.xy[f].reshape(-1, 2), away.xy[f].reshape(-1, 2)]) # (players, 2)
        on_pitch = ~np.isnan(players).any(axis=1)
        image.set_data(control[i])
        dots.set_offsets(players[on_pitch])
        dots.set_array(team[on_pitch])
        ball_dot.set_offsets(ball.xy[f, :2])
        ax.set_title(f"{title}   {f / home.framerate:.1f} s   home (red) controls {control[i].mean():.0%}")

    FuncAnimation(fig, update, frames=len(frames)).save(path, writer="ffmpeg", fps=home.framerate, dpi=VIDEO_DPI,
                                                        extra_args=["-crf", str(VIDEO_CRF)])
    return path