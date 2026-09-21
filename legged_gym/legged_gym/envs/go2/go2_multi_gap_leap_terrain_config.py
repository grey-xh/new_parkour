"""Shared BarrierTrack layout for multi-gap teacher and student tasks."""

from legged_gym.utils.helpers import merge_dict


NUM_GAPS = 3
MIN_GAP_WIDTH = 0.3
MAX_GAP_WIDTH = 0.5
GAP_SPACING = 1.0
TRACK_BLOCK_LENGTH = MAX_GAP_WIDTH + GAP_SPACING
FIRST_GAP_OFFSET = GAP_SPACING
LANDING_MARGIN = 0.5


def make_multi_gap_barrier_kwargs(
    base_kwargs,
    *,
    num_gaps=NUM_GAPS,
    min_gap_width=MIN_GAP_WIDTH,
    max_gap_width=MAX_GAP_WIDTH,
    gap_spacing=GAP_SPACING,
    track_block_length=TRACK_BLOCK_LENGTH,
    first_gap_offset=FIRST_GAP_OFFSET,
):
    """Return an isolated multi-Gap layout with exact edge spacing.

    ``track_block_length`` and ``first_gap_offset`` deliberately remain
    independent of ``gap_spacing``.  Compact-spacing experiments therefore
    move only Gap2 while keeping Gap1 at the location learned by the original
    leap policy.
    """

    num_gaps = int(num_gaps)
    min_gap_width = float(min_gap_width)
    max_gap_width = float(max_gap_width)
    gap_spacing = float(gap_spacing)
    track_block_length = float(track_block_length)
    first_gap_offset = float(first_gap_offset)
    if num_gaps < 1:
        raise ValueError("num_gaps must be positive")
    if not 0.0 < min_gap_width <= max_gap_width:
        raise ValueError("Gap widths must satisfy 0 < min <= max")
    if gap_spacing < 0.0:
        raise ValueError("gap_spacing must be non-negative")
    if first_gap_offset < 0.0:
        raise ValueError("first_gap_offset must be non-negative")
    if first_gap_offset + max_gap_width > track_block_length + 1.0e-9:
        raise ValueError(
            "The widest first Gap does not fit in its BarrierTrack block"
        )

    return merge_dict(
        base_kwargs,
        dict(
            options=["leap"],
            randomize_obstacle_order=True,
            n_obstacles_per_track=num_gaps,
            track_block_length=track_block_length,
            leap=merge_dict(
                base_kwargs["leap"],
                dict(
                    length=[min_gap_width, max_gap_width],
                    gap_spacing=gap_spacing,
                    initial_offset=first_gap_offset,
                ),
            ),
            terminal_flat_block=True,
            add_perlin_noise=False,
            border_perlin_noise=False,
        ),
    )


def conservative_success_pos_x(
    landing_margin=LANDING_MARGIN,
    *,
    num_gaps=NUM_GAPS,
    max_gap_width=MAX_GAP_WIDTH,
    gap_spacing=GAP_SPACING,
    track_block_length=TRACK_BLOCK_LENGTH,
    first_gap_offset=FIRST_GAP_OFFSET,
):
    """Position beyond the farthest possible final gap edge."""

    return (
        float(track_block_length)
        + float(first_gap_offset)
        + int(num_gaps) * float(max_gap_width)
        + (int(num_gaps) - 1) * float(gap_spacing)
        + float(landing_margin)
    )
