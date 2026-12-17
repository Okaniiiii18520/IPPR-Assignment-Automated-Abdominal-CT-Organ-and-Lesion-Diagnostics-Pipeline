import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
import numpy as np
from PIL import Image, ImageTk
sys.path.insert(0, str(Path(__file__).resolve().parent / "source"))
import classification as cls
import member1_adapter as m1a
import members as mem
import pipeline as pipe
import segmentation as seg
#Prototype: one group interface for all four members, plus member 1's standalone pipeline when member1_liver/ exists
#Pick a member, one of that member's images (or open any image file) and one of the member's two algorithms
#A member image is segmented as soon as it is selected
#An opened image file is only shown until the Segment button is pressed
#For an opened file the ground truth is read from the file masks/<same name> in the folder of the image when it exists
#The window then shows the original image, the mask (in the middle) and the result outlined on the original image
#Run with: python app.py

#=========================
#Task 1: Window and layout
#=========================
#--- Section 1: Settings ---
#The algorithms are tuned for 512 x 512 CT slices
IMAGE_SIZE = 512
#Size of each of the three views on the screen
DISPLAY_SIZE = 340
MEMBER_ORGAN = {k: cls.member_organ(k) for k in seg.MEMBER_ALGORITHMS}
#Member 1's standalone pipeline (member1_liver/) is listed as one more entry when that folder exists
OWN = "own"
if m1a.available():
    MEMBER_ORGAN[OWN] = "liver"
MEMBER_IDS = list(MEMBER_ORGAN)
#Text of the member box, e.g. "Member 1 - liver"
def member_text(member):
    if member == OWN:
        return "Member 1 (own pipeline) - liver"
    return f"Member {member} - {MEMBER_ORGAN[member]}"
#Text of the algorithm box, e.g. "multiotsu (thresholding)"
def algorithm_text(member, which):
    if member == OWN:
        return m1a.ALGORITHMS[which]
    name = seg.MEMBER_ALGORITHMS[member][which]
    return f"{name} ({seg.ALGORITHMS[name][0]})"
#Convert an array (gray 0-255 or RGB) to an image the window can show
def to_photo(array):
    return ImageTk.PhotoImage(Image.fromarray(array).resize((DISPLAY_SIZE, DISPLAY_SIZE)))
#--- Section 2: The window ---
class PrototypeApp:
    def __init__(self, root):
        self.root = root
        root.title("IPPR prototype - abdominal CT organ / lesion segmentation")
        self.gray, self.truth, self.rows = None, None, []
        #Label mask (0 background, 1 liver, 2 tumor) of an opened file, and whether it still waits for the Segment button
        self.labels, self.pending = None, False
        #Pixel size in mm of the current image (only member 1's own pipeline needs it, None = unknown)
        self.spacing = None
        self.show_truth = tk.BooleanVar(value = False)
        self.build_controls()
        self.build_views()
        self.status = tk.Label(root, text = "Choose a member and an image", anchor = "w", justify = "left")
        self.status.pack(fill = "x", padx = 10, pady = 6)
        self.on_member_change()
    #Top bar: member, algorithm, ground-truth switch, open file, segment button
    def build_controls(self):
        bar = tk.Frame(self.root)
        bar.pack(fill = "x", padx = 10, pady = 8)
        tk.Label(bar, text = "Member").pack(side = "left")
        self.member_box = ttk.Combobox(bar, state = "readonly", width = 30, values = [member_text(k) for k in MEMBER_ORGAN])
        self.member_box.current(0)
        self.member_box.pack(side = "left", padx = 6)
        self.member_box.bind("<<ComboboxSelected>>", lambda e: self.on_member_change())
        tk.Label(bar, text = "Algorithm").pack(side = "left", padx = (12, 0))
        self.algorithm_box = ttk.Combobox(bar, state = "readonly", width = 38)
        self.algorithm_box.pack(side = "left", padx = 6)
        self.algorithm_box.bind("<<ComboboxSelected>>", lambda e: self.refresh())
        tk.Checkbutton(bar, text = "Show ground truth (green)", variable = self.show_truth, command = self.refresh).pack(side = "left", padx = 12)
        tk.Button(bar, text = "Open image file...", command = self.open_file).pack(side = "left", padx = 4)
        tk.Button(bar, text = "Segment", command = self.run).pack(side = "left", padx = 4)
    #Middle: list of the member's images and the three views
    def build_views(self):
        body = tk.Frame(self.root)
        body.pack(fill = "both", expand = True, padx = 10)
        side = tk.Frame(body)
        side.pack(side = "left", fill = "y")
        tk.Label(side, text = "Member images").pack(anchor = "w")
        self.listbox = tk.Listbox(side, width = 34, height = 22, exportselection = False)
        self.listbox.pack(side = "left", fill = "y")
        scroll = tk.Scrollbar(side, command = self.listbox.yview)
        scroll.pack(side = "left", fill = "y")
        self.listbox.config(yscrollcommand = scroll.set)
        self.listbox.bind("<<ListboxSelect>>", lambda e: self.on_select_image())
        self.views = {}
        for title in ("Original", "Mask", "Result outline"):
            box = tk.Frame(body)
            box.pack(side = "left", padx = 6)
            tk.Label(box, text = title).pack()
            label = tk.Label(box, width = DISPLAY_SIZE, height = DISPLAY_SIZE, bg = "black")
            label.pack()
            self.views[title] = label
    #Show an array in one of the views (the label keeps a reference so the image is not garbage collected)
    def show(self, title, array):
        photo = to_photo(array)
        self.views[title].config(image = photo, width = DISPLAY_SIZE, height = DISPLAY_SIZE)
        self.views[title].image = photo

#==============================
#Task 2: Behavior of the window
#==============================
#--- Section 1: Member and image selection ---
    #Member (1-4) currently chosen
    def member(self):
        return MEMBER_IDS[self.member_box.current()]
    #Algorithm number (0 or 1) currently chosen
    def which(self):
        return max(self.algorithm_box.current(), 0)
    #A new member: refill the algorithm box and the image list, then show the first image
    def on_member_change(self):
        member = self.member()
        self.algorithm_box.config(values = [algorithm_text(member, w) for w in range(2)])
        self.algorithm_box.current(0)
        if member == OWN:
            self.rows = m1a.image_rows()
        else:
            table = mem.member_table(member)
            self.rows = [r for _, r in table.iterrows()]
        self.listbox.delete(0, "end")
        for r in self.rows:
            has_organ = int(r["has_organ"]) if "has_organ" in r else 1
            self.listbox.insert("end", f"{r['split']} | {Path(r['image']).name} | {'organ' if has_organ else 'no organ'}")
        if self.rows:
            self.listbox.selection_set(0)
            self.on_select_image()
    #A new image from the member's list: load it with its ground truth and segment it
    def on_select_image(self):
        picked = self.listbox.curselection()
        if not picked:
            return
        r = self.rows[picked[0]]
        if self.member() == OWN:
            self.gray, self.truth = m1a.load_image(r["image"]), m1a.load_image(r["mask"]) > 0
            self.spacing = r["spacing"]
        else:
            self.gray = mem.load_image(r["image"])
            self.truth = mem.binary_mask(mem.load_image(r["mask"]), MEMBER_ORGAN[self.member()])
        self.labels = None
        self.run()
    #Any image file (for example a test image from the lecturer)
    #The image is only shown, and the algorithm runs when the Segment button is pressed
    #The ground truth is the file masks/<same name> next to the image when it exists, otherwise there is none
    def open_file(self):
        path = filedialog.askopenfilename(filetypes = [("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff")])
        if not path:
            return
        img = Image.open(path).convert("L")
        if img.size != (IMAGE_SIZE, IMAGE_SIZE):
            img = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BICUBIC)
        self.gray, self.truth, self.labels = np.array(img), None, None
        self.spacing = None
        mask_path = Path(path).parent / "masks" / Path(path).name
        if mask_path.exists():
            labels = Image.open(mask_path)
            if labels.size != (IMAGE_SIZE, IMAGE_SIZE):
                labels = labels.resize((IMAGE_SIZE, IMAGE_SIZE), Image.NEAREST)
            self.labels = np.array(labels)
        self.listbox.selection_clear(0, "end")
        self.pending = True
        self.show("Original", self.gray)
        blank = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype = np.uint8)
        self.show("Mask", blank)
        self.show("Result outline", blank)
        truth_text = "ground truth found" if self.labels is not None else "no ground truth"
        self.status.config(text = f"{Path(path).name} loaded ({truth_text}) | press Segment")
    #Ground truth of the current image for the chosen member (liver for members 1 and 2, tumor for members 3 and 4)
    def current_truth(self):
        if self.labels is not None:
            return mem.binary_mask(self.labels, MEMBER_ORGAN[self.member()])
        return self.truth
    #Redraw after a change of algorithm or of the ground-truth switch, but not before Segment was pressed on an opened file
    def refresh(self):
        if not self.pending:
            self.run()
#--- Section 2: Segmentation and display ---
    #Run the chosen algorithm of the chosen member on the current image and update the three views
    def run(self):
        if self.gray is None:
            return
        member, which = self.member(), self.which()
        self.pending = False
        truth = self.current_truth()
        self.status.config(text = "Segmenting...")
        self.root.update_idletasks()
        try:
            if member == OWN:
                out = m1a.segment_for_display(which, self.gray, truth, self.show_truth.get(), self.spacing)
            else:
                out = pipe.segment_for_display(member, which, self.gray, truth, self.show_truth.get())
        except Exception as err:
            messagebox.showerror("Segmentation failed", str(err))
            return
        self.show("Original", self.gray)
        self.show("Mask", (out["mask"] * 255).astype(np.uint8))
        self.show("Result outline", out["overlay"])
        text = (f"{member_text(member)} | {algorithm_text(member, which)} | found {out['area']} px "
                f"({MEMBER_ORGAN[member]} {'present' if out['present'] else 'not found'})")
        if out["dice"] is not None:
            text += f" | Dice {out['dice']:.3f}, IoU {out['iou']:.3f} against the ground truth"
        else:
            text += " | no ground truth for this image"
        if out.get("diagnosis"):
            text += f" | classifier: {out['diagnosis']}" + ("" if self.spacing else " (pixel size not known, so less reliable)")
        self.status.config(text = text)

if __name__ == "__main__":
    root = tk.Tk()
    PrototypeApp(root)
    root.mainloop()
