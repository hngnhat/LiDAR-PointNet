#!/usr/bin/env python3
# Modified visualize.py with 3-WINDOW support (Raw/GT/Pred) and BOUNDING BOX

import argparse
import os
import yaml
from auxiliary.laserscan import LaserScan, SemLaserScan
from auxiliary.laserscanvis1 import LaserScanVis  # Import modified version

if __name__ == '__main__':
    parser = argparse.ArgumentParser("./visualize.py")
    parser.add_argument(
        '--dataset', '-d',
        type=str,
        required=True,
        help='Dataset to visualize. No Default',
    )
    parser.add_argument(
        '--config', '-c',
        type=str,
        required=False,
        default="config/semantic-kitti.yaml",
        help='Dataset config file. Defaults to %(default)s',
    )
    parser.add_argument(
        '--sequence', '-s',
        type=str,
        default="00",
        required=False,
        help='Sequence to visualize. Defaults to %(default)s',
    )
    parser.add_argument(
        '--predictions', '-p',
        type=str,
        default=None,
        required=False,
        help='Alternate location for predictions folder. '
        'Must point to directory containing the predictions in the proper format '
        ' (see readme). This will enable 3-window mode: Raw/GT/Pred'
        'Defaults to %(default)s',
    )
    parser.add_argument(
        '--ignore_semantics', '-i',
        dest='ignore_semantics',
        default=False,
        action='store_true',
        help='Ignore semantics. Visualizes uncolored pointclouds.'
        'Defaults to %(default)s',
    )
    parser.add_argument(
        '--do_instances', '-o',
        dest='do_instances',
        default=False,
        required=False,
        action='store_true',
        help='Visualize instances too. Defaults to %(default)s',
    )
    parser.add_argument(
        '--ignore_images', '-r',
        dest='ignore_images',
        default=False,
        required=False,
        action='store_true',
        help='Ignore range image projections. Defaults to %(default)s',
    )
    parser.add_argument(
        '--link', '-l',
        dest='link',
        default=False,
        required=False,
        action='store_true',
        help='Link viewpoint changes across windows. Defaults to %(default)s',
    )
    parser.add_argument(
        '--offset',
        type=int,
        default=0,
        required=False,
        help='Sequence to start. Defaults to %(default)s',
    )
    parser.add_argument(
        '--ignore_safety',
        dest='ignore_safety',
        default=False,
        required=False,
        action='store_true',
        help='Normally you want the number of labels and ptcls to be the same,'
        ', but if you are not done inferring this is not the case, so this disables'
        ' that safety.'
        'Defaults to %(default)s',
    )
    parser.add_argument(
        '--color_learning_map',
        dest='color_learning_map',
        default=False,
        required=False,
        action='store_true',
        help='Apply learning map to color map: visualize only classes that were trained on',
    )
    # NEW: Bounding box arguments
    parser.add_argument(
        '--show_bboxes',
        dest='show_bboxes',
        default=True,
        action='store_true',
        help='Draw 3D bounding boxes around rare objects (default: True)',
    )
    parser.add_argument(
        '--no_bboxes',
        dest='show_bboxes',
        action='store_false',
        help='Disable bounding boxes',
    )
    
    FLAGS, unparsed = parser.parse_known_args()

    # print summary of what we will do
    print("*" * 80)
    print("INTERFACE:")
    print("Dataset", FLAGS.dataset)
    print("Config", FLAGS.config)
    print("Sequence", FLAGS.sequence)
    print("Predictions", FLAGS.predictions)
    print("ignore_semantics", FLAGS.ignore_semantics)
    print("do_instances", FLAGS.do_instances)
    print("ignore_images", FLAGS.ignore_images)
    print("link", FLAGS.link)
    print("ignore_safety", FLAGS.ignore_safety)
    print("color_learning_map", FLAGS.color_learning_map)
    print("show_bboxes", FLAGS.show_bboxes)
    print("offset", FLAGS.offset)
    print("*" * 80)

    # open config file
    try:
        print("Opening config file %s" % FLAGS.config)
        CFG = yaml.safe_load(open(FLAGS.config, 'r'))
    except Exception as e:
        print(e)
        print("Error opening yaml file.")
        quit()

    # fix sequence name
    FLAGS.sequence = '{0:02d}'.format(int(FLAGS.sequence))

    # does sequence folder exist?
    scan_paths = os.path.join(FLAGS.dataset, "sequences",
                              FLAGS.sequence, "velodyne")
    if os.path.isdir(scan_paths):
        print(f"Sequence folder {scan_paths} exists! Using sequence from {scan_paths}")
    else:
        print(f"Sequence folder {scan_paths} doesn't exist! Exiting...")
        quit()

    # populate the pointclouds
    scan_names = [os.path.join(dp, f) for dp, dn, fn in os.walk(
        os.path.expanduser(scan_paths)) for f in fn]
    scan_names.sort()

    # Get ground truth labels
    label_names = None
    if not FLAGS.ignore_semantics:
        label_paths = os.path.join(FLAGS.dataset, "sequences",
                                   FLAGS.sequence, "labels")
        if os.path.isdir(label_paths):
            print(f"Labels folder {label_paths} exists! Using labels from {label_paths}")
        else:
            print(f"Labels folder {label_paths} doesn't exist! Exiting...")
            quit()

        # populate the label names
        label_names = [os.path.join(dp, f) for dp, dn, fn in os.walk(
            os.path.expanduser(label_paths)) for f in fn]
        label_names.sort()

        # check that there are same amount of labels and scans
        if not FLAGS.ignore_safety:
            assert(len(label_names) == len(scan_names))

    # NEW: Get prediction labels (for 3rd window)
    pred_names = None
    if FLAGS.predictions is not None and not FLAGS.ignore_semantics:
        pred_paths = os.path.join(FLAGS.predictions, "sequences",
                                 FLAGS.sequence, "predictions")
        if os.path.isdir(pred_paths):
            print(f"✓ Predictions folder {pred_paths} exists! Using predictions from {pred_paths}")
            pred_names = [os.path.join(dp, f) for dp, dn, fn in os.walk(
                os.path.expanduser(pred_paths)) for f in fn if ".label" in f]
            pred_names.sort()
            print(f"✓ Found {len(pred_names)} prediction files")
            
            # Safety check
            if not FLAGS.ignore_safety and len(pred_names) != len(scan_names):
                print(f"WARNING: {len(pred_names)} predictions vs {len(scan_names)} scans!")
                print("Use --ignore_safety to bypass this check")
                quit()
        else:
            print(f"⚠ Predictions folder {pred_paths} doesn't exist!")
            print(f"  Will show only 2 windows (Raw + GT)")

    # create a scan
    if FLAGS.ignore_semantics:
        scan = LaserScan(project=True)
    else:
        color_dict = CFG["color_map"]
        if FLAGS.color_learning_map:
            learning_map_inv = CFG["learning_map_inv"]
            learning_map = CFG["learning_map"]
            color_dict = {key:color_dict[learning_map_inv[learning_map[key]]] for key, value in color_dict.items()}

        scan = SemLaserScan(color_dict, project=True)

    # create a visualizer
    semantics = not FLAGS.ignore_semantics
    instances = FLAGS.do_instances
    images = not FLAGS.ignore_images
    if not semantics:
        label_names = None
    
    # NEW: Create visualizer with 3 windows if predictions available
    vis = LaserScanVis(scan=scan,
                       scan_names=scan_names,
                       label_names=label_names,
                       pred_names=pred_names,  # NEW: Pass predictions
                       offset=FLAGS.offset,
                       semantics=semantics, 
                       instances=instances and semantics, 
                       images=images, 
                       link=FLAGS.link,
                       show_bboxes=FLAGS.show_bboxes,
                       color_dict=color_dict if semantics else None)  # NEW: Pass color_dict

    # print instructions
    print("\n" + "="*80)
    print("KEYBOARD CONTROLS:")
    print("="*80)
    print("  n          : Toggle AUTO-PLAY (play/pause)")
    print("  →  (Right) : Manual next scan (pauses auto-play)")
    print("  ←  (Left)  : Manual previous scan (pauses auto-play)")
    print("  b          : Previous scan (pauses auto-play)")
    print("  ↑  (Up)    : Increase playback speed")
    print("  ↓  (Down)  : Decrease playback speed")
    print("  t          : Toggle bounding boxes")
    print("  q          : Quit (exit program)")
    print("="*80)
    
    if pred_names:
        print("\n✓ 3-WINDOW MODE ENABLED")
        print("  Left   (White): Raw point cloud (intensity)")
        print("  Middle (Green): Ground truth labels")
        print("  Right  (Red):   Model predictions")
    else:
        print("\n✓ 2-WINDOW MODE (no predictions)")
        print("  Left  (White): Raw point cloud (intensity)")
        print("  Right (Green): Ground truth labels")
    print("="*80 + "\n")

    # run the visualizer
    vis.run()