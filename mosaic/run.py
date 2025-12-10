import cv2
import argparse
import numpy as np
import onnxruntime as ort
import time
import logging
from multiprocessing import Process, Queue, Lock

from utils import multiclass_nms_class_agnostic

def make_parser():
    parser = argparse.ArgumentParser("Mosaic parser")
    parser.add_argument("-p", "--path", type=str, help="video path for mosaic")
    parser.add_argument("--save_result", action="store_true", help="save result") # TODO
    parser.add_argument("--infer_shape", "-i", default=[640, 640], help="input video shape [width, height]")
    parser.add_argument("--onnx_path", "-c", type=str, default="weights/yolox.onnx", help="onnx file path")
    return parser

class UrlSrcBin:
    @staticmethod
    def read(path, queue, lock):
        '''
        read frame from video
        '''
        cap = cv2.VideoCapture(path)
        assert cap.isOpened(), f"{path} stream is not opened"

        flag = True
        while flag:
            success, frame = cap.read()
            if success:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rst = (True, frame)
            else:
                rst = (False, np.empty(1,1,3))
                flag = False
            lock.acquire()
            queue.put(rst)
            lock.release()

class MosaicOSD:
    @staticmethod
    def mosaic(sink_queue, src_queue):
        '''
        mosaic image
        
        :param img: RGB channel image
        :param box List[int]: xtl, ytl, w, h 
        '''
        while True:
            if sink_queue.qsize()==0:
                continue
            img, boxes = sink_queue.get()
            for box in boxes:
                x1,y1,x2,y2 = [int(i) for i in box]
                cropped_image = np.zeros_like(img[y1:y2,x1:x2,...])
                img[y1:y2,x1:x2,...] = cropped_image
            src_queue.put(img)

class Infer:
    def __init__(self, infer_shape, path):
        self.ort_sess = ort.InferenceSession(path)
        self.infer_shape = infer_shape

    def inference(self, img):
        padded_img, ratio = self.preproc(img, self.infer_shape)

        output = self.ort_sess.run(None, {"input": padded_img})

        boxes, scores = output[0][0], output[1][0]
        boxes /= ratio

        dets = multiclass_nms_class_agnostic(boxes, scores, nms_thr=0.45, score_thr=0.1)
        final_boxes = dets[:, :4]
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
    osd = MosaicOSD()
    infer = Infer(args.infer_shape, args.onnx_path)

    lock = Lock()

    frame_buffer = Queue()
    osd_sink_buffer = Queue()
    osd_src_buffer = Queue()

    processes = [Process(target=UrlSrcBin.read, args=(args.path, frame_buffer, lock)), 
                 Process(target=MosaicOSD.mosaic, args=(osd_sink_buffer, osd_src_buffer,))]
    for p in processes:
        p.start()

    try:
        while True:
            qsize = frame_buffer.qsize()

            # if qsize==0:
            #     continue
            if qsize>20:
                logging.warning("buffer is dropped (infer latency is too high)")
                for _ in range(5):
                    frame_buffer.get()
            success, frame = frame_buffer.get()
            if success:
                infer_frame = frame.copy()
                boxes = infer.inference(infer_frame)
                osd_sink_buffer.put((frame, boxes))
            else:
                break
            
            if osd_src_buffer.qsize()==0:
                continue
            frame = osd_src_buffer.get()
            cv2.imshow('Mosaic', frame)
            if cv2.waitKey(1) == ord('q'):
                break
    finally:
        for p in processes:
            p.join()

if __name__=="__main__":
    args = make_parser().parse_args()
    main(args)