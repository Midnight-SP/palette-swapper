import sys
from PIL import Image
import numpy as np
import os

def read_image_hex(path):
    print(f'Reading image: {path}')
    img = Image.open(path).convert('RGBA')
    arr = np.array(img)
    flat_pixels = arr.reshape(-1, 4)
    hex_colors = [tuple(px) for px in flat_pixels]
    unique_colors = sorted(set(hex_colors))
    total_pixels = len(hex_colors)
    print(f'Image {path} loaded:')
    print(f'  Total pixels: {total_pixels}')
    print(f'  Unique colors: {len(unique_colors)}')
    return img.size, hex_colors, unique_colors, arr

def sort_colors(hex_colors):
    print(f'Sorting {len(hex_colors)} colors')
    sorted_colors = sorted(hex_colors)
    print('Colors sorted')
    return sorted_colors

def match_palette_bijective(src_colors, tgt_colors):
    print(f'Building bijective palette mapping (skipping fully transparent)')
    from scipy.optimize import linear_sum_assignment
    # src_colors and tgt_colors are unique color lists
    src_palette = [c for c in src_colors if c[3] != 0]
    tgt_palette = [c for c in tgt_colors if c[3] != 0]
    # If palettes are different sizes, pad the smaller one with black (or any color)
    if len(src_palette) > len(tgt_palette):
        tgt_palette += [(0,0,0,255)] * (len(src_palette) - len(tgt_palette))
    elif len(tgt_palette) > len(src_palette):
        src_palette += [(0,0,0,255)] * (len(tgt_palette) - len(src_palette))
    src_arr = np.array(src_palette)
    tgt_arr = np.array(tgt_palette)
    # Cost matrix: Euclidean distance in RGB, shape (N, N)
    cost = np.linalg.norm(src_arr[:, None, :3] - tgt_arr[None, :, :3], axis=2)
    row_ind, col_ind = linear_sum_assignment(cost)
    # Build mapping dict
    mapping = {src_palette[i]: tgt_palette[j] for i, j in zip(row_ind, col_ind)}
    # For transparent, map to itself
    mapping.update({c: c for c in src_colors if c[3] == 0})
    print('Bijective color matching complete')
    return mapping

def apply_palette(arr, orig_colors, new_colors):
    print('Applying new palette to image (skipping fully transparent)')
    flat = arr.reshape(-1, 4)
    swapped = []
    for px in flat:
        px_tuple = tuple(px)
        if px_tuple[3] == 0:
            swapped.append(px)
        else:
            mapped = new_colors.get(px_tuple, px_tuple)
            swapped.append(mapped[:3] + (px_tuple[3],))
    swapped = np.array(swapped, dtype=np.uint8)
    print('Palette applied')
    return swapped.reshape(arr.shape)

def main(img1_path, img2_path):
    print('--- Starting palette swap process ---')
    size1, pixels1, unique1, arr1 = read_image_hex(img1_path)
    size2, pixels2, unique2, arr2 = read_image_hex(img2_path)
    print('Matching palettes for first image...')
    mapping1 = match_palette_bijective(unique1, unique2)
    print('Matching palettes for second image...')
    mapping2 = match_palette_bijective(unique2, unique1)
    print('Applying swapped palette to first image...')
    out1 = apply_palette(arr1, pixels1, mapping1)
    print('Applying swapped palette to second image...')
    out2 = apply_palette(arr2, pixels2, mapping2)
    out1_name = 'swapped_' + os.path.basename(img1_path)
    out2_name = 'swapped_' + os.path.basename(img2_path)
    Image.fromarray(out1, 'RGBA').save(out1_name)
    print(f'Saved {out1_name}')
    Image.fromarray(out2, 'RGBA').save(out2_name)
    print(f'Saved {out2_name}')
    print('--- Palette swap process complete ---')

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print('Usage: python swap_palette.py image1.png image2.png')
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
