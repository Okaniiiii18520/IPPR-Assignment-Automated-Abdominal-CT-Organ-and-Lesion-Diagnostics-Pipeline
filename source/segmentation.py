import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_multiotsu, threshold_local, sobel
from skimage.segmentation import watershed, flood, morphological_chan_vese, slic
from sklearn.cluster import KMeans
from skimage.measure import regionprops, label
import enhancement as enh
#Phase 2: Morphological Processing & Organ Segmentation
#Input images are 2-D uint8 (0-255) windowed slices (see utilities.hu_to_gray) and all masks are boolean arrays (True = pixel belongs to the organ / lesion)
#Everything above Task 3 is shared by all members, while Task 3 holds the per-member algorithms and the common segment(gray, member) interface

#================================
#Task 1: Morphological Operations
#================================
#--- Section 1: Custom Structuring Elements (SE) ---
#Disk SE of the given radius (isotropic: grows/shrinks objects equally in all directions)
def disk_se(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
#Elliptical structuring element with different horizontal (rx) and vertical (ry) radii, used to cut thin bridges that are mostly horizontal or vertical (e.g. liver-stomach contact)
def ellipse_se(rx, ry):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rx + 1, 2 * ry + 1))
#Cross-shaped SE (4-connected): removes less than a disk, preserves thin diagonal parts
def cross_se(radius):
    return cv2.getStructuringElement(cv2.MORPH_CROSS, (2 * radius + 1, 2 * radius + 1))
#Line structuring element of the given length and angle in degrees (0 = horizontal, 90 = vertical)
#Opening with it removes structures thinner than the line in that direction
def line_se(length, angle = 0):
    size = length if length % 2 == 1 else length + 1
    se = np.zeros((size, size), np.uint8)
    c = size // 2
    dx, dy = np.cos(np.deg2rad(angle)) * c, -np.sin(np.deg2rad(angle)) * c
    cv2.line(se, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1, 1)
    return se
#--- Section 2: Basic Morphological Operations ---
#Erosion: a pixel stays only if the whole SE fits inside the mask (shrinks, removes thin links)
def erode(mask, se, iterations = 1):
    return cv2.erode(mask.astype(np.uint8), se, iterations = iterations).astype(bool)
#Dilation: a pixel is set if the SE touches the mask (grows, bridges small gaps)
def dilate(mask, se, iterations = 1):
    return cv2.dilate(mask.astype(np.uint8), se, iterations = iterations).astype(bool)
#Opening (erosion then dilation): disconnects touching organs and removes small specks
def opening(mask, se):
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, se).astype(bool)
#Closing (dilation then erosion): fills small holes and gaps while keeping the outline
def closing(mask, se):
    return cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, se).astype(bool)
#Fill every internal void of the mask (e.g. a dark tumor left as a hole inside the liver mask)
def fill_holes(mask):
    return ndi.binary_fill_holes(mask)
#Remove connected components smaller than min_area pixels
def remove_small_components(mask, min_area):
    lab, n = ndi.label(mask)
    if n == 0:
        return mask.astype(bool)
    sizes = ndi.sum(mask, lab, range(1, n + 1))
    keep = np.isin(lab, 1 + np.where(sizes >= min_area)[0])
    return keep

#========================================
#Task 2: Segmentation Strategy Comparison
#========================================
#--- Section 1: Shared helpers (spatial prior, preprocessing) ---
#Expected liver centroid as a fraction of the body bounding box (x from the image left, y from the top), measured as the mean ground-truth liver centroid of the training patients (std about 0.07 in x and y)
LIVER_PRIOR = (0.27, 0.43)
#Plausible median gray level (liver window L50/W350) of liver tissue
#It rejects fat/air (too dark) and contrast-filled bowel or bone (too bright), and non-contrast liver (about 55 HU) maps to about 131
LIVER_GRAY_RANGE = (105, 200)
#Tolerance (std) of the spatial prior; wider than the measured spread to cope with unusual anatomy
PRIOR_STD = (0.12, 0.12)
#Bounding box (y0, y1, x0, x1) of the body mask
def body_bbox(body):
    ys, xs = np.where(body)
    return ys.min(), ys.max(), xs.min(), xs.max()
#Gaussian weight in (0, 1] of how close a point (cy, cx) lies to the expected liver centroid
def prior_weight(cy, cx, bbox):
    y0, y1, x0, x1 = bbox
    fx, fy = (cx - x0) / max(x1 - x0, 1), (cy - y0) / max(y1 - y0, 1)
    return float(np.exp(-0.5 * (((fx - LIVER_PRIOR[0]) / PRIOR_STD[0]) ** 2 + ((fy - LIVER_PRIOR[1]) / PRIOR_STD[1]) ** 2)))
#Expected liver centroid in pixel coordinates (row, col) for this body
def prior_seed(bbox):
    y0, y1, x0, x1 = bbox
    return int(y0 + LIVER_PRIOR[1] * (y1 - y0)), int(x0 + LIVER_PRIOR[0] * (x1 - x0))
#Picks the connected component that is both large and close to the expected liver position (score = area * spatial prior weight)
#Returns the chosen component (empty mask if none) and its score
def select_liver_component(mask, bbox):
    lab, n = ndi.label(mask)
    best, best_score = np.zeros(mask.shape, bool), 0.0
    for i in range(1, n + 1):
        comp = lab == i
        cy, cx = ndi.center_of_mass(comp)
        score = comp.sum() * prior_weight(cy, cx, bbox)
        if score > best_score:
            best, best_score = comp, score
    return best, best_score
#Edge-preserving smoothing applied before segmentation (bilateral, chosen in Phase 1)
def smooth_for_segmentation(gray):
    return enh.bilateral_smooth(gray)
#--- Section 2: Strategy A - Multi-Otsu Thresholding ---
#Multi-Otsu thresholds computed from the histogram of body pixels only, because the air outside the body would otherwise dominate
#Otsu picks the thresholds that maximize the between-class variance
def multiotsu_thresholds(gray, body, classes = 4):
    return threshold_multiotsu(gray[body], classes = classes, nbins = 256)
#Strategy A: Multi-Otsu classes, then morphological cleaning, then a spatially selected component
#Every class except the darkest (fat/air) is tried as the "liver class" and the one whose cleaned component has the best score (area x spatial prior) wins
#Returns the organ mask and the thresholds used
def strategy_a_organ(gray, body, classes = 4, open_r = 5, close_r = 9):
    bbox = body_bbox(body)
    th = multiotsu_thresholds(gray, body, classes)
    labels = np.digitize(gray, th)
    best, best_score = np.zeros(gray.shape, bool), 0.0
    for k in range(1, classes):
        cand = (labels == k) & body
        #Opening disconnects the liver from touching organs (stomach, muscle, vessels)
        cand = opening(cand, disk_se(open_r))
        comp, score = select_liver_component(cand, bbox)
        #Skip classes whose component does not have a liver-like median intensity
        if comp.any() and not (LIVER_GRAY_RANGE[0] <= np.median(gray[comp]) <= LIVER_GRAY_RANGE[1]):
            continue
        if score > best_score:
            best, best_score = comp, score
    if best.any():
        #Closing + hole filling recover the boundary and the dark lesions inside the liver
        best = fill_holes(closing(best, disk_se(close_r)))
        best = opening(best, disk_se(3))
        best, _ = select_liver_component(best, bbox)
    return best, th
#--- Section 3: Strategy B - Marker-Controlled Watershed ---
#Strategy B: watershed on the gradient magnitude, with markers placed from the spatial prior
#The sure-foreground marker is the pixels connected to the prior seed whose intensity is close to the liver intensity, and the sure-background marker is everything outside the body, much darker/brighter than the liver, or far from the seed region
def strategy_b_organ(gray, body, tol = 28, fg_erode = 8, bg_dilate = 15):
    bbox = body_bbox(body)
    sy, sx = prior_seed(bbox)
    #Robust liver intensity estimate: median of the body pixels in a window around the prior seed
    win = np.zeros(gray.shape, bool)
    win[max(sy - 15, 0):sy + 16, max(sx - 15, 0):sx + 16] = True
    sample = gray[win & body]
    #Only liver-like intensities vote, so fat/air/bone inside the window do not bias the estimate
    sample = sample[(sample >= LIVER_GRAY_RANGE[0]) & (sample <= LIVER_GRAY_RANGE[1])]
    if sample.size < 50:
        return np.zeros(gray.shape, bool), 0.0
    ref = np.median(sample)
    band = body & (np.abs(gray.astype(np.int16) - ref) <= tol)
    band = opening(band, disk_se(3))
    #Keep the band component that is large and close to the expected position
    coarse, _ = select_liver_component(band, bbox)
    if not coarse.any():
        return coarse, ref
    #markers: eroded coarse region is certainly liver, far-away / out-of-band pixels are certainly not
    fg = erode(coarse, disk_se(fg_erode))
    if not fg.any():
        fg = coarse
    bg = ~dilate(coarse, disk_se(bg_dilate)) | ~body
    markers = np.zeros(gray.shape, np.int32)
    markers[bg] = 1
    markers[fg] = 2
    grad = sobel(gray.astype(np.float64) / 255.0)
    ws = watershed(grad, markers) == 2
    ws = fill_holes(closing(ws, disk_se(7)))
    ws = opening(ws, disk_se(3))
    ws, _ = select_liver_component(ws, bbox)
    return ws, ref
#--- Section 4: Lesion segmentation inside the organ ---
#Hypo-dense lesion detection: finds pixels clearly darker than the typical liver intensity inside the eroded organ
#k = number of robust standard deviations below the liver median, min_drop = minimum drop in gray levels, and floor = darkest allowed lesion gray level (fat in fissures and the gallbladder are darker than any tumor)
#Candidates must also be compact (solidity) so thin dark vessels are not reported as lesions
def segment_lesion(gray, organ, k = 2.0, min_drop = 10, min_area = 60, edge_r = 8, floor = 95, min_solidity = 0.8):
    if organ.sum() < 500:
        return np.zeros(gray.shape, bool)
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.5)
    #Erode the organ so the darker boundary pixels (partial volume, fat) are not taken as lesion
    inner = erode(organ, disk_se(edge_r))
    if inner.sum() < 200:
        return np.zeros(gray.shape, bool)
    vals = smooth[inner].astype(np.float64)
    med = np.median(vals)
    sigma = 1.4826 * np.median(np.abs(vals - med))
    thr = med - max(k * sigma, min_drop)
    cand = inner & (smooth < thr) & (smooth > floor)
    cand = opening(cand, disk_se(2))
    cand = closing(cand, disk_se(3))
    cand = remove_small_components(cand, min_area)
    #Shape filter: keep compact blobs only
    out = np.zeros(gray.shape, bool)
    lab = label(cand)
    for r in regionprops(lab):
        if r.solidity >= min_solidity:
            out[lab == r.label] = True
    return out

#===========================================
#Task 3: Per-member algorithms (members 1-4)
#===========================================
#Every member uses two classical algorithms from two different categories, different from the other members:
#Member 1 (liver): Multi-Otsu thresholding [thresholding] + marker-controlled watershed [region/edge]
#Member 2 (liver): adaptive (local) thresholding [thresholding] + seeded region growing [region-based]
#Member 3 (tumor): local-background thresholding [thresholding] + Chan-Vese level set [active contour]
#Member 4 (tumor): Canny edges + edge-bounded dark regions [edge-based] + SLIC superpixel merging [region-based]
#Tumor algorithms work inside a liver mask from locate_liver() (plus reclaim_dark_tissue() for members 3 and 4, and exo_tissue() for all of them except local-background) unless a liver mask is passed in, and passing the ground-truth liver measures the tumor step on its own
#--- Section 1: Image-only helpers (members' images are 8-bit PNGs, not HU) ---
#Body mask from the windowed gray image (in the liver window, air below -125 HU is clipped to gray 0)
#Takes the largest connected component and fills lung / bowel gas
def body_mask_gray(gray, thresh = 1):
    b = opening(gray >= thresh, disk_se(3))
    lab, n = ndi.label(b)
    if n == 0:
        return b
    sizes = ndi.sum(b, lab, range(1, n + 1))
    return ndi.binary_fill_holes(lab == (1 + int(np.argmax(sizes))))
#Liver mask used as the search region of the tumor algorithms (Multi-Otsu strategy of member 1)
def locate_liver(gray, body = None):
    body = body_mask_gray(gray) if body is None else body
    organ, _ = strategy_a_organ(smooth_for_segmentation(gray), body)
    return organ
#Reclaim step: large tumors are darker than the liver, so the Multi-Otsu liver class leaves them out of the search region and the tumor algorithms never see them
#This adds back dark-but-not-black tissue that lies inside the convex hull of the liver mask and is wrapped by the liver
#A candidate piece is kept if it is at least min_area pixels and the liver covers at least min_wrap of its border
def reclaim_dark_tissue(gray, organ, min_gray = 86, max_gray = 235, min_wrap = 0.45, min_area = 150):
    if organ.sum() < 500:
        return organ
    contours, _ = cv2.findContours(organ.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = np.zeros(organ.shape, np.uint8)
    cv2.drawContours(hull, [cv2.convexHull(np.vstack(contours))], -1, 1, -1)
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.5)
    cand = (hull > 0) & ~organ & (smooth >= min_gray) & (smooth <= max_gray)
    lab, n = ndi.label(opening(cand, disk_se(3)))
    out = organ.copy()
    for i in range(1, n + 1):
        piece = lab == i
        if piece.sum() < min_area:
            continue
        border = dilate(piece, disk_se(4)) & ~piece
        if border.sum() > 0 and (border & organ).sum() / border.sum() >= min_wrap:
            out |= piece
    return fill_holes(closing(out, disk_se(5)))
#Exo step: tumors that stick out of the liver outline lie outside the convex hull that the reclaim step looks at
#This looks for such tissue in a ring around the search area (radius collar_r): a smooth, compact piece that is darker than the liver median by at least drop gray levels, not too dark, free of bright bone edges, and in clear contact with the liver
#The idea comes from a classmate's "exo mask", and this version was written for this project
#Returns the tissue that is added to the search area
def exo_tissue(gray, liver, plain, collar_r = 71, lo = 94, drop = 16, max_grad = 25, min_area = 1200, max_frac = 0.45, min_solidity = 0.62, min_contact = 0.20, min_contact_px = 110, max_std = 24, min_mean = 108):
    area = int(liver.sum())
    if area < 4000:
        return np.zeros(gray.shape, bool)
    smooth = cv2.GaussianBlur(gray, (5, 5), 1.2)
    grad = cv2.morphologyEx(smooth, cv2.MORPH_GRADIENT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    core = erode(plain, disk_se(8))
    med = float(np.median(smooth[core])) if core.any() else 160.0
    body_in = erode(body_mask_gray(gray), disk_se(11))
    collar = cv2.dilate(liver.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * collar_r + 1, 2 * collar_r + 1))) > 0
    cand = collar & ~liver & body_in & ~dilate(gray >= 230, disk_se(6)) & (smooth >= lo) & (smooth <= min(152, med - drop)) & (grad <= max_grad)
    cand = fill_holes(opening(cand, disk_se(5)))
    out = np.zeros(gray.shape, bool)
    lab = label(cand)
    for r in regionprops(lab):
        if r.area < min_area or r.area > max_frac * area or r.solidity < min_solidity:
            continue
        piece = lab == r.label
        mean, std = float(smooth[piece].mean()), float(smooth[piece].std())
        if mean < min_mean or med - mean < drop or std > max_std:
            continue
        ring = dilate(piece, disk_se(5)) & ~piece
        contact = int((ring & liver).sum())
        if ring.sum() == 0 or contact / ring.sum() < min_contact or contact < min_contact_px:
            continue
        out |= piece
    return out
#--- Section 2: Extra liver algorithms (member 2) ---
#Adaptive (local) thresholding: a pixel is liver if it is brighter than the Gaussian-weighted mean of its block_size x block_size neighborhood minus offset, and has a liver-like gray level
#block_size is the "filter size" of the algorithm (an odd number of pixels)
def adaptive_organ(gray, body, block_size = 51, offset = 10, open_r = 5, close_r = 9):
    bbox = body_bbox(body)
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.5)
    local = threshold_local(smooth, block_size, method = "gaussian", offset = offset)
    cand = (smooth > local) & body & (smooth >= LIVER_GRAY_RANGE[0] - 10) & (smooth <= LIVER_GRAY_RANGE[1] + 10)
    cand = opening(cand, disk_se(open_r))
    comp, _ = select_liver_component(cand, bbox)
    if comp.any():
        comp = fill_holes(closing(comp, disk_se(close_r)))
        comp = opening(comp, disk_se(3))
        comp, _ = select_liver_component(comp, bbox)
    return comp
#Seeded region growing: starts at the seed given by the spatial prior and absorbs every connected pixel whose gray level is within +-tol of the liver reference intensity (the median of liver-like pixels around the seed)
def seeded_region_growing_organ(gray, body, tol = 22, open_r = 7, close_r = 9):
    bbox = body_bbox(body)
    sy, sx = prior_seed(bbox)
    smooth = cv2.medianBlur(gray, 7)
    win = np.zeros(gray.shape, bool)
    win[max(sy - 15, 0):sy + 16, max(sx - 15, 0):sx + 16] = True
    sample = smooth[win & body]
    sample = sample[(sample >= LIVER_GRAY_RANGE[0]) & (sample <= LIVER_GRAY_RANGE[1])]
    if sample.size < 50:
        return np.zeros(gray.shape, bool)
    ref = int(np.median(sample))
    #flood() grows from the seed pixel, so the seed pixel is given the reference value
    img = smooth.copy()
    img[sy, sx] = ref
    grown = flood(img, (sy, sx), tolerance = tol) & body
    #Opening cuts thin bridges to touching organs, then the largest, best-placed component is kept
    grown = opening(grown, disk_se(open_r))
    comp, _ = select_liver_component(grown, bbox)
    if comp.any():
        comp = fill_holes(closing(comp, disk_se(close_r)))
        comp, _ = select_liver_component(comp, bbox)
    return comp
#--- Section 3: Tumor algorithms (members 3 and 4) ---
#Prepares the smoothed image and the eroded liver (boundary pixels mix with fat and neighbors)
#Returns (smooth, inner, liver median, robust sigma), and inner is None when the liver is too small
def _lesion_context(gray, organ, edge_r = 8, ref_organ = None):
    if organ.sum() < 500:
        return None
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.5)
    inner = erode(organ, disk_se(edge_r))
    if inner.sum() < 200:
        return None
    #ref_organ: take the median and spread from this mask (the plain liver) and not from the search area, because the reclaimed dark tissue would shift them
    ref_inner = erode(ref_organ, disk_se(edge_r)) if ref_organ is not None else inner
    if ref_inner.sum() < 200:
        ref_inner = inner
    vals = smooth[ref_inner].astype(np.float64)
    med = np.median(vals)
    return smooth, inner, med, 1.4826 * np.median(np.abs(vals - med))
#Shared clean-up of tumor candidates: smooth the outline, drop specks and non-compact blobs
def _clean_lesion(cand, min_area = 60, min_solidity = 0.8):
    cand = closing(opening(cand, disk_se(2)), disk_se(3))
    cand = remove_small_components(cand, min_area)
    out = np.zeros(cand.shape, bool)
    lab = label(cand)
    for r in regionprops(lab):
        if r.solidity >= min_solidity:
            out[lab == r.label] = True
    return out
#Extra, member 3's earlier algorithm 1 (replaced by local_background): k-means clustering of the liver gray levels (k clusters)
#The darkest cluster is the tumor if it is clearly darker than the liver median (min_drop gray levels) and brighter than fat (floor)
def kmeans_lesion(gray, organ, k = 4, min_drop = 6, floor = 95, min_area = 60, min_solidity = 0.8):
    ctx = _lesion_context(gray, organ)
    if ctx is None:
        return np.zeros(gray.shape, bool)
    smooth, inner, med, _ = ctx
    vals = smooth[inner].astype(np.float64).reshape(-1, 1)
    km = KMeans(n_clusters = k, n_init = 5, random_state = 0).fit(vals)
    dark = int(np.argmin(km.cluster_centers_[:, 0]))
    if km.cluster_centers_[dark, 0] > med - min_drop:
        return np.zeros(gray.shape, bool)
    cand = np.zeros(gray.shape, bool)
    cand[inner] = km.labels_ == dark
    return _clean_lesion(cand & (smooth > floor), min_area, min_solidity)
#Member 3, algorithm 2: morphological Chan-Vese level set (active contour without edges) inside the liver
#The contour starts from the dark pixels and evolves to separate two regions of different mean intensity, and the image outside the liver is set to the liver median so it does not attract the contour
def chan_vese_lesion(gray, organ, min_drop = 10, n_iter = 40, smoothing = 2, floor = 95, min_area = 60, min_solidity = 0.8, ref_organ = None):
    ctx = _lesion_context(gray, organ, ref_organ = ref_organ)
    if ctx is None:
        return np.zeros(gray.shape, bool)
    smooth, inner, med, sigma = ctx
    init = inner & (smooth < med - min_drop)
    if init.sum() < min_area:
        return np.zeros(gray.shape, bool)
    img = smooth.astype(np.float64) / 255.0
    img[~inner] = med / 255.0
    ys, xs = np.where(dilate(inner, disk_se(5)))
    sl = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    cv = morphological_chan_vese(img[sl], num_iter = n_iter, init_level_set = init[sl].astype(np.uint8), smoothing = smoothing).astype(bool)
    #The level set has no notion of "dark": keep the side whose mean is darker
    inside = np.zeros(gray.shape, bool)
    inside[sl] = cv
    dark_side = inside if smooth[inside & inner].mean() < smooth[~inside & inner].mean() else ~inside
    return _clean_lesion(dark_side & inner & (smooth > floor) & (smooth < med - 0.5 * min_drop), min_area, min_solidity)
#Clean-up of the Canny tumor candidates: a blob that is not compact is often a tumor joined to a dark vessel, so it is not thrown away but cut apart with larger and larger openings until compact pieces are left
#Every piece gets the score (darkness below the liver median) x sqrt(area), and pieces far below the best score of the image are dropped
def _split_lesion(cand, smooth, med, open_r, keep, min_area = 100, min_solidity = 0.75):
    cand = closing(opening(cand, disk_se(open_r)), disk_se(3))
    compact = lambda m: m.sum() >= min_area and regionprops(m.astype(np.uint8))[0].solidity >= min_solidity
    pieces = []
    lab, n = ndi.label(cand)
    for i in range(1, n + 1):
        blob = lab == i
        found = [blob] if compact(blob) else []
        for r in (3, 5, 7, 9):
            if found:
                break
            parts, m = ndi.label(opening(blob, disk_se(r)))
            found = [parts == j for j in range(1, m + 1) if compact(parts == j)]
        pieces += [((med - smooth[p].mean()) * np.sqrt(p.sum()), p) for p in found]
    out = np.zeros(cand.shape, bool)
    best = max((score for score, _ in pieces), default = 0)
    for score, p in pieces:
        if score >= keep * best:
            out |= p
    return out
#Member 4, algorithm 1: edge-based
#Canny edges (on a more strongly blurred image, so noise gives no edges) cut the dark tissue of the liver into separate regions, and a region is a tumor when it is clearly darker than the liver median and enough of its outline lies on an edge
#The outline does not have to be a closed edge loop, because the edge of a faint tumor nearly always has gaps
def canny_lesion(gray, organ, edge_r = 4, blur = 2.5, low = 15, high = 30, min_drop = 12, soft = 0.85, floor = 95, min_edge = 0.4, open_r = 3, keep = 0.4):
    ctx = _lesion_context(gray, organ, edge_r)
    if ctx is None:
        return np.zeros(gray.shape, bool)
    smooth, inner, med, _ = ctx
    edges = cv2.Canny(cv2.GaussianBlur(gray, (0, 0), blur), low, high) > 0
    dark = inner & (smooth < med - soft * min_drop) & (smooth > floor)
    lab, n = ndi.label(opening(dark & ~dilate(edges, disk_se(1)), disk_se(2)))
    near_edge = dilate(edges, disk_se(3))
    cand = np.zeros(gray.shape, bool)
    for i in range(1, n + 1):
        region = lab == i
        if region.sum() < 30 or smooth[region].mean() > med - min_drop:
            continue
        #Grow back the pixels that the edge line took away, then measure the share of the outline that lies on an edge
        region = dilate(region, disk_se(2))
        outline = region & ~erode(region, disk_se(1))
        if near_edge[outline].mean() >= min_edge:
            cand |= region & inner
    return _split_lesion(cand & (smooth > floor), smooth, med, open_r, keep)
#Member 4, algorithm 2: region-based
#SLIC superpixels (small regions of similar gray level) are computed inside the eroded liver, and superpixels whose mean is clearly below the liver median are merged into the tumor
def superpixel_lesion(gray, organ, seg_px = 60, compactness = 0.05, min_drop = 10, floor = 95, min_area = 60, min_solidity = 0.8):
    ctx = _lesion_context(gray, organ)
    if ctx is None:
        return np.zeros(gray.shape, bool)
    smooth, inner, med, _ = ctx
    sp = slic(smooth.astype(np.float64) / 255.0, n_segments = max(int(inner.sum() // seg_px), 10),
              compactness = compactness, mask = inner, channel_axis = None, start_label = 1)
    cand = np.zeros(gray.shape, bool)
    for i in range(1, sp.max() + 1):
        region = sp == i
        if region.sum() > 0 and floor < smooth[region].mean() < med - min_drop:
            cand |= region
    return _clean_lesion(cand & inner, min_area, min_solidity)
#Member 3, algorithm 1: local-background thresholding
#A smooth map of the healthy liver brightness is built from the healthy pixels only, so the liver's own brightness drift (not only a single median) is removed, and a pixel is a tumor core when it is clearly darker than this local background
#Cores grow into the softer dark edge (hysteresis), and a blob is accepted only if it is darker than a ring of liver tissue around it and that ring lies mostly inside the liver
def local_background_lesion(gray, organ, bg_sigma = 30, core_k = 1.6, min_core = 12, grow_ratio = 0.6, ring_in = 4, ring_out = 12, min_contrast = 7.5, min_wrap = 0.45, floor = 95, min_area = 60, min_solidity = 0.6):
    ctx = _lesion_context(gray, organ)
    if ctx is None:
        return np.zeros(gray.shape, bool)
    smooth, inner, med, sigma = ctx
    sm = smooth.astype(np.float32)
    sigma = float(np.clip(sigma, 4.0, 14.0))
    #Healthy tissue = close to the liver median and away from dark blobs
    healthy = inner & (sm >= med - 1.3 * sigma) & (sm <= med + 2.5 * sigma)
    dark = opening(inner & (sm < med - 1.4 * sigma), disk_se(2))
    if dark.any():
        healthy &= ~dilate(dark, disk_se(8))
    if healthy.sum() < 400:
        healthy = inner
    #Local background = blurred healthy pixels divided by the blurred healthy weight (so tumors do not pull it down), kept near the liver median where there is little healthy support
    w = healthy.astype(np.float32)
    num = cv2.GaussianBlur(sm * w, (0, 0), bg_sigma)
    den = cv2.GaussianBlur(w, (0, 0), bg_sigma)
    bg = np.where(den > 1e-3, num / np.maximum(den, 1e-3), med)
    bg = np.clip(bg, med - 8, med + 10)
    deficit = bg - sm
    #Cores = clearly darker than the local background, then grown into the softer dark pixels next to them
    t_core = max(core_k * sigma, min_core)
    core = inner & (deficit >= t_core) & (sm > floor)
    core = fill_holes(opening(core, disk_se(2)))
    if not core.any():
        return np.zeros(gray.shape, bool)
    soft = inner & (deficit >= grow_ratio * t_core) & (sm > floor)
    lab_s, _ = ndi.label(soft)
    keep_ids = np.unique(lab_s[core])
    keep_ids = keep_ids[keep_ids > 0]
    grown = np.isin(lab_s, keep_ids) & dilate(core, disk_se(6))
    #Accept a blob only if it is darker than the ring of liver tissue around it, and that ring is mostly liver (a dark spot next to the liver edge or a vessel is rejected)
    lab, n = ndi.label(grown | core)
    cand = np.zeros(gray.shape, bool)
    scores = []
    H, W = gray.shape
    pad = ring_out + 2
    for i, sl in enumerate(ndi.find_objects(lab), start = 1):
        y0, y1 = max(sl[0].start - pad, 0), min(sl[0].stop + pad, H)
        x0, x1 = max(sl[1].start - pad, 0), min(sl[1].stop + pad, W)
        box = (slice(y0, y1), slice(x0, x1))
        comp = lab[box] == i
        if comp.sum() < min_area:
            continue
        ring_all = dilate(comp, disk_se(ring_out)) & ~dilate(comp, disk_se(ring_in))
        ring = ring_all & inner[box]
        if ring.sum() < 20 or ring.sum() / ring_all.sum() < min_wrap:
            continue
        contrast = sm[box][ring].mean() - sm[box][comp].mean()
        if contrast >= min_contrast:
            scores.append((i, contrast))
    if not scores:
        return np.zeros(gray.shape, bool)
    #Drop blobs whose contrast is far below the strongest blob of the image
    best = max(c for _, c in scores)
    keep_c = min(13.0, max(min_contrast, 0.35 * best)) if best >= 18 else min_contrast
    for i, c in scores:
        if c >= keep_c:
            cand |= lab == i
    return _clean_lesion(cand, min_area, min_solidity)
#--- Section 4: Registry and the common interface ---
#name -> (category, target, function)
#target "liver" functions are called as f(gray, body), target "tumor" functions as f(gray, liver_mask)
ALGORITHMS = {
    "multiotsu": ("thresholding", "liver", lambda gray, body: strategy_a_organ(gray, body)[0]),
    "watershed": ("region / edge (marker-controlled)", "liver", lambda gray, body: strategy_b_organ(gray, body)[0]),
    "adaptive": ("thresholding (local)", "liver", adaptive_organ),
    "seeded_region_growing": ("region-based", "liver", seeded_region_growing_organ),
    "kmeans": ("clustering", "tumor", kmeans_lesion),
    "chan_vese": ("active contour (level set)", "tumor", chan_vese_lesion),
    "canny": ("edge-based", "tumor", canny_lesion),
    "superpixel": ("region-based (superpixels)", "tumor", superpixel_lesion),
    "threshold": ("thresholding (robust median / MAD)", "tumor", segment_lesion),
    "local_background": ("thresholding (local background)", "tumor", local_background_lesion),
}
#The two algorithms of each member (the "threshold" tumor baseline and k-means are extras that are not assigned to a member)
MEMBER_ALGORITHMS = {1: ("multiotsu", "watershed"),
                     2: ("adaptive", "seeded_region_growing"),
                     3: ("local_background", "chan_vese"),
                     4: ("canny", "superpixel")}
#Common interface used by the notebooks and the prototype: segment(gray, member, which) returns a boolean mask (liver for members 1-2, tumor for members 3-4)
#which = 0 or 1 picks the member's first or second algorithm, and organ is an optional liver mask for tumor members
def segment(gray, member, which = 0, organ = None):
    name = MEMBER_ALGORITHMS[member][which]
    return segment_with(gray, name, organ)
#Tumor algorithms that search the liver mask plus the reclaimed dark tissue (see reclaim_dark_tissue)
RECLAIM_ALGORITHMS = ("local_background", "chan_vese", "canny", "superpixel")
#Of these, the algorithms that take the liver median and spread from the plain liver and not from the enlarged search area (Chan-Vese reacts strongly to a shifted reference brightness, local-background does not gain from it)
PLAIN_LIVER_STATS_ALGORITHMS = ("chan_vese",)
#Chan-Vese also gets the exo step (exo_tissue), which raised its training Dice a lot
#Local-background did not gain from it
#Both algorithms of member 4 get it as well
EXO_ALGORITHMS = ("chan_vese", "canny", "superpixel")
#Share of the border of a reclaimed piece that the liver must cover (min_wrap of reclaim_dark_tissue), for the algorithms that do not use the default of 0.45
#Both algorithms of member 4 use a stricter 0.6, chosen on the training images only
RECLAIM_MIN_WRAP = {"canny": 0.6, "superpixel": 0.6}
#Run any algorithm of the registry by name (used to compare extra algorithms)
def segment_with(gray, name, organ = None):
    _, target, fn = ALGORITHMS[name]
    smooth = smooth_for_segmentation(gray)
    body = body_mask_gray(gray)
    if target == "liver":
        return fn(smooth, body)
    if organ is None:
        organ = locate_liver(gray, body)
        if name in RECLAIM_ALGORITHMS:
            plain = organ
            organ = reclaim_dark_tissue(gray, organ, min_wrap = RECLAIM_MIN_WRAP.get(name, 0.45))
            if name in EXO_ALGORITHMS:
                organ = fill_holes(organ | exo_tissue(gray, organ, plain))
            if name in PLAIN_LIVER_STATS_ALGORITHMS:
                return fn(gray, organ, ref_organ = plain)
    return fn(gray, organ)