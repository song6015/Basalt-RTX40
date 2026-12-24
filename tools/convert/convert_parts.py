"""Part cutting for convert.py, split out so convert.py stays under the file-length limit."""
from pathlib import Path


def cut_parts(part_cut, die):
    """After a conversion: a pack over --max-part-gb is cut where it lies into NAME-01.basalt, NAME-02.basalt, ..."""
    if part_cut is None or not Path(part_cut[0]).is_file() or Path(part_cut[0]).stat().st_size <= part_cut[1]:
        return []
    import model_file as M
    try:
        files = M.split_in_place(part_cut[0], part_cut[1])
        M.ModelFile(files[0])
    except (ValueError, OSError) as e:
        die(f"{part_cut[0]}: {e}")
    for f in files:
        print(f"part {f}  {Path(f).stat().st_size} bytes")
    return files