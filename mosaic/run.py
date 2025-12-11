import cv2
import argparse
import numpy as np
import onnxruntime as ort
import time
import logging
from multiprocessing import Process, Queue, Lock
from tracker.byte_tracker import BYTETracker

from utils import multiclass_nms_class_agnostic

logging.basicConfig(level=logging.INFO)

def make_parser():
    parser = argparse.ArgumentParser("Mosaic parser")
    parser.add_argument("-p", "--path", type=str, help="video path for mosaic")
    parser.add_argument("--save_result", action="store_true", help="save result") # TODO
    parser.add_argument("--infer_shape", "-i", default=[640, 640], help="input video shape [width, height]")
    parser.add_argument("--onnx_path", "-c", type=str, default="mosaic/weights/yolox.onnx", help="onnx file path")
    parser.add_argument("--buf_size", "-b", type=int, default=500, help="queue buffer size")
    parser.add_argument("--output_size", "-o", default=[600, 600], help="output video frame size")

    parser.add_argument("--track_thresh", type=float, default=0.5, help="tracking confidence threshold")
    parser.add_argument("--track_buffer", type=int, default=30, help="the frames for keep lost tracks")
    parser.add_argument("--match_thresh", type=float, default=0.8, help="matching threshold for tracking")
    parser.add_argument(
        "--aspect_ratio_thresh", type=float, default=1.6,
        help="threshold for filtering out boxes of which aspect ratio are above the given value."
    )
    parser.add_argument('--min_box_area', type=float, default=2, help='filter out tiny boxes')
    parser.add_argument("--mot20", dest="mot20", default=False, action="store_true", help="test mot20.")
    return parser

class UrlSrcBin:
    @staticmethod
    def read(path, queue):
        '''
        read frame from video
        '''
        cap = cv2.VideoCapture(path)
        assert cap.isOpened(), f"{path} stream is not opened"
        logging.info(f"[UrlSrcBin] {path} is open")
        while True:
            success, frame = cap.read()
            time.sleep(0.03)
            if success:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rst = (True, frame)
                queue.put(rst)
            else:
                logging.info("[UrlSrcBin] EOS")
                rst = (False, None)
                queue.put(rst)
                break

class MosaicOSD:
    @staticmethod
    def mosaic(sink_queue, src_queue):
        '''
        mosaic image
        
        :param img: RGB channel image
        :param box List[int]: xtl, ytl, w, h 
        '''
        while True:
            flag, img, boxes = sink_queue.get()
            if not flag:
                src_queue.put((False, None))
                break

            for box in boxes:
                x1,y1,x2,y2 = [int(i) for i in box]
                cropped_image = np.zeros_like(img[y1:y2,x1:x2,...])
                img[y1:y2,x1:x2,...] = cropped_image
            src_queue.put((True, img))
        
        logging.info("[MosaicOSD] EOS")

class Infer:
    def __init__(self, infer_shape, path):
        self.ort_sess = ort.InferenceSession(path)
        self.infer_shape = infer_shape
        logging.info(f"[Infer] onnxruntime init")

    def inference(self, img):
        padded_img, ratio = self.preproc(img, self.infer_shape)

        output = self.ort_sess.run(None, {"input": padded_img})

        boxes, scores = output[0][0], output[1][0]
        boxes /= ratio

        dets = multiclass_nms_class_agnostic(boxes, scores, nms_thr=0.45, score_thr=0.05)
        final_boxes = np.empty((0,5)) if isinstance(dets, type(None)) else dets[:, :5]
        return final_boxes

    def preproc(self, img, input_size):
        if len(img.shape) == 3:
            padded_img = np.ones((input_size[0], input_size[1], 3), dtype=np.uint8) * 114
        else:
            padded_img = np.ones(input_size, dtype=np.uint8) * 114

        r = min(input_size[0] / img.shape[0], input_size[1] / img.shape[1])
        resized_img = cv2.resize(
            img,
            (int(img.shape[1] * r), int(img.shape[0] * r)),
            interpolation=cv2.INTER_LINEAR,
        ).astype(np.uint8)
        padded_img[: int(img.shape[0] * r), : int(img.shape[1] * r)] = resized_img

        padded_img = padded_img.transpose((2,0,1))[np.newaxis, ...]
        padded_img = np.ascontiguousarray(padded_img, dtype=np.float32)
        return padded_img, r

def main(args):
    infer = Infer(args.infer_shape, args.onnx_path)
    tracker = BYTETracker(args, frame_rate=30)
    writer = cv2.VideoWriter('output.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 30, args.output_size)

    frame_src_buffer = Queue()
    osd_sink_buffer = Queue()
    osd_src_buffer = Queue()

    processes = [Process(target=UrlSrcBin.read, args=(args.path, frame_src_buffer), daemon=True), 
                 Process(target=MosaicOSD.mosaic, args=(osd_sink_buffer, osd_src_buffer,), daemon=True)]
    for p in processes:
        p.start()

    while True:
        qsize = frame_src_buffer.qsize()

        if qsize>args.buf_size:
            logging.warning("buffer is dropped (infer latency is too high)")
            for _ in range(3):
                frame_buffer_flag, _ = frame_src_buffer.get()
                if not frame_buffer_flag:
                    osd_sink_buffer.put((False, None, None))
        
        success, frame = frame_src_buffer.get()
        if success:
            height, width = frame.shape[:2]
            online_tlbrs = []
            boxes = infer.inference(frame)
            online_targets = tracker.update(boxes, (height, width), (height, width))
            for t in online_targets:
                online_tlbrs.append(t.tlbr)
            
            boxes = np.stack(online_tlbrs, axis=0) if len(online_tlbrs) else np.empty((0, 4))
            osd_sink_buffer.put((True, frame, boxes))
        else:
            osd_sink_buffer.put((False, None, None))
        
        flag, frame = osd_src_buffer.get()
        if flag:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            frame = cv2.resize(frame, args.output_size)
            if args.save_result:
                writer.write(frame)
            else:
                cv2.imshow('Mosaic', frame)
                if cv2.waitKey(1) == ord('q'):
                    break
        else:
            break

if __name__=="__main__":
    args = make_parser().parse_args()
    main(args)