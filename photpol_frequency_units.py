"""Unit conversions for analysis inputs, plot labels, and exported peaks."""

DEFAULT_FREQUENCY_UNIT = "c/d"
FREQUENCY_SCALES = {"c/d": 1.0, "mHz": 1_000.0 / 86_400, "µHz": 1_000_000.0 / 86_400}
FREQUENCY_SUFFIXES = {"mHz": "mhz", "µHz": "uhz"}


def frequency_label(value_cpd, unit, precision=".6g"):
    value = value_cpd * FREQUENCY_SCALES[unit]
    return f"{value:{precision}} {unit}"


def format_frequency_axis(ax, unit, *, label=True):
    """Display the selected unit with tick positions in the original c/d coordinates."""
    if label:
        ax.set_xlabel(f"Frequency [{unit}]")
    scale = FREQUENCY_SCALES[unit]
    if scale == 1.0:
        return

    from matplotlib.ticker import AutoLocator, FuncFormatter

    class FrequencyLocator(AutoLocator):
        def tick_values(self, vmin, vmax):
            return super().tick_values(vmin * scale, vmax * scale) / scale

    ax.xaxis.set_major_locator(FrequencyLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value * scale:.9g}"))
    ax.fmt_xdata = lambda value: frequency_label(value, unit, ".9g")


def add_frequency_columns(table, unit, columns):
    """Append display-unit frequencies without changing existing c/d columns."""
    suffix = FREQUENCY_SUFFIXES.get(unit)
    if suffix is None:
        return table
    scale = FREQUENCY_SCALES[unit]
    return table.assign(**{
        f"{column.removesuffix('_cpd')}_{suffix}": table[column] * scale
        for column in columns
        if column in table
    })
