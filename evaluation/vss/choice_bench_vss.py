import torch
from torchvision import transforms
import json
from tqdm import tqdm
import os
import numpy as np
from torch.utils.data import Dataset
import requests
import time
import re

def get_prompt2(conv):
    ret = conv.system + conv.sep
    count = 0
    for role, message in conv.messages:
        count += 1
        if count == len(conv.messages):
            ret += role + ": " + message
        else:
            if message:
                ret += role + ": " + message + conv.sep
            else:
                ret += role + ":"
    return ret

class MLVU(Dataset):
    def __init__(self, data_dir, data_list):
        self.data_list = []
        for k, v in data_list.items():
            with open(os.path.join(data_dir, v[0]), 'r') as f:
                json_data = json.load(f)
            for data in json_data:
                self.data_list.append({
                    'task_type': k,
                    'prefix': v[1],
                    'data_type': v[2],
                    'data': data
                })
        
    
    def __str__(self):
        len_list = {}
        option_list = {}
        for data in self.data_list:
            if data['task_type'] not in len_list:
                len_list[data['task_type']] = 0
            len_list[data['task_type']] += 1
            if data['task_type'] not in option_list:
                option_list[data['task_type']] = 0
            option_list[data['task_type']] += len(data['data']['candidates'])
        
        correct = 0
        total = 0
        res = f"There are {len(self.data_list)} videos as follow:\n"
        for k, v in len_list.items():
            correct += len_list[k]
            total += option_list[k]
            res += f"{v} for {k} ({option_list[k]} options => {len_list[k]/option_list[k]*100:.2f}%)\n"
            correct = correct + 1 / option_list[k]
        res += f"Total random accuracy: {correct/total*100:.2f}%"
        return res.rstrip()
        
    def __len__(self):
        return len(self.data_list)
    
    def get_index(self, bound, fps, max_frame, first_idx=0):
        if bound:
            start, end = bound[0], bound[1]
        else:
            start, end = -100000, 100000
        start_idx = max(first_idx, round(start * fps))
        end_idx = min(round(end * fps), max_frame)
        seg_size = float(end_idx - start_idx) / self.num_segments
        frame_indices = np.array([
            int(start_idx + (seg_size / 2) + np.round(seg_size * idx))
            for idx in range(self.num_segments)
        ])
        return frame_indices
    

    def qa_template(self, data):
        question = f"Question: {data['question']}\n"
        question += "Options:\n"
        answer = data['answer']
        answer_idx = -1
        for idx, c in enumerate(data['candidates']):
            question += f"({chr(ord('A') + idx)}) {c}\n"
            if c == answer:
                answer_idx = idx
        question = question.rstrip()
        answer = f"({chr(ord('A') + answer_idx)}) {answer}"
        return question, answer

    def __getitem__(self, idx):
        video_path = os.path.join(self.data_list[idx]['prefix'], self.data_list[idx]['data']['video'])
        question, answer = self.qa_template(self.data_list[idx]['data'])
            
        return {
            'video': video_path, 
            'question': question, 
            'answer': answer,
            'task_type': self.data_list[idx]['task_type']
        }


class VSSVideoProcessor:
    """Interface to Video Search and Summarization app"""
    
    def __init__(self, base_url="http://localhost:12345"):
        self.base_url = base_url.rstrip('/')
        self.upload_url = f"{self.base_url}/manager/videos"
        self.search_url = f"{self.base_url}/manager/search/query"
        self.uploaded_videos = {}  # Track uploaded video IDs
        
    def upload_video(self, video_path):
        """Upload video to VSS and get video ID"""
        if not os.path.exists(video_path):
            print(f"Video file not found: {video_path}")
            return None
            
        filename = os.path.basename(video_path)
        
        # Check if already uploaded
        print(f"Debug upload_video: checking if {video_path} in uploaded_videos")
        print(f"Debug upload_video: uploaded_videos keys = {list(self.uploaded_videos.keys())}")
        if video_path in self.uploaded_videos:
            print(f"Debug upload_video: Video already uploaded, returning {self.uploaded_videos[video_path]}")
            return self.uploaded_videos[video_path]
        
        try:
            # Upload video via pipeline manager
            with open(video_path, 'rb') as f:
                files = {'video': (filename, f, 'video/mp4')}
                data = {'tags': 'mlvu,evaluation'}
                
                response = requests.post(
                    self.upload_url,
                    files=files,
                    data=data,
                    timeout=300
                )
                
            if response.status_code == 201:
                video_id = response.json().get('videoId')
                self.uploaded_videos[video_path] = video_id
                print(f"Uploaded {filename} -> {video_id}")
                
                # Wait for video processing to complete
                self._wait_for_video_processing(video_id)
                return video_id
            else:
                print(f"Upload failed: {response.status_code} {response.text}")
                return None
                
        except Exception as e:
            print(f"Error uploading video {video_path}: {str(e)}")
            return None
    
    def load_pipeline_mappings(self, pipeline_file):
        """Load video to pipeline ID mappings from file"""
        if not os.path.exists(pipeline_file):
            print(f"Pipeline file not found: {pipeline_file}")
            return
        
        try:
            with open(pipeline_file, 'r') as f:
                # Support both JSON and simple text formats
                content = f.read().strip()
                if content.startswith('{'):
                    # JSON format: {"video_path": {"video_id": "...", "pipeline_id": "..."}}
                    import json
                    mappings = json.load(f)
                    for video_path, data in mappings.items():
                        if isinstance(data, dict):
                            video_id = data.get('video_id')
                            pipeline_id = data.get('pipeline_id')
                        else:
                            # Backward compatibility: {"video_path": "pipeline_id"}
                            pipeline_id = data
                            video_id = f"vid_{hash(video_path) % 10000}"
                        
                        self.uploaded_videos[video_path] = video_id
                        self.uploaded_videos[video_id + '_pipeline'] = pipeline_id
                else:
                    # Text format supports multiple formats:
                    # video_path=pipeline_id (auto-generate video_id)
                    # video_path,video_id,pipeline_id (explicit video_id)
                    f.seek(0)
                    for line in f:
                        line = line.strip()
                        if not line or line.startswith('#'):
                            continue
                            
                        if ',' in line:
                            # Format: video_path,video_id,pipeline_id
                            parts = line.split(',', 2)
                            if len(parts) == 3:
                                video_path, video_id, pipeline_id = [p.strip() for p in parts]
                                self.uploaded_videos[video_path] = video_id
                                self.uploaded_videos[video_id + '_pipeline'] = pipeline_id
                        elif '=' in line:
                            # Format: video_path=pipeline_id (auto-generate video_id)
                            video_path, pipeline_id = line.split('=', 1)
                            video_path, pipeline_id = video_path.strip(), pipeline_id.strip()
                            video_id = f"vid_{hash(video_path) % 10000}"
                            self.uploaded_videos[video_path] = video_id
                            self.uploaded_videos[video_id + '_pipeline'] = pipeline_id
            
            print(f"Loaded {len([k for k in self.uploaded_videos.keys() if '_pipeline' in k])} pipeline mappings")
        except Exception as e:
            print(f"Error loading pipeline mappings: {str(e)}")
    
    def has_pipeline_id(self, video_path):
        """Check if video has a pipeline ID (either existing or from file)"""
        video_id = self.uploaded_videos.get(video_path)  # Gets "6989cea4-7e17-4c6d-81b5-3b10153ad7cb"
        print(f"Debug has_pipeline_id: video_path={video_path}, video_id={video_id}")
        print(f"Debug has_pipeline_id: uploaded_videos keys={list(self.uploaded_videos.keys())}")
        if video_id is None:
            return False
        pipeline_exists = video_id + '_pipeline' in self.uploaded_videos
        print(f"Debug has_pipeline_id: checking '{video_id}_pipeline', exists={pipeline_exists}")
        return pipeline_exists
    
    def _wait_for_video_processing(self, video_id, max_wait=900):
        """Wait for video to be processed and embeddings created"""
        print(f"Waiting for video {video_id} to be processed...")
        
        # Check if we have a pipeline ID for this video
        pipeline_id = self.uploaded_videos.get(video_id + '_pipeline')
        if not pipeline_id:
            print(f"No pipeline ID found for video {video_id}")
            return False
        
        for i in range(max_wait // 60):
            try:
                # Check pipeline status using states endpoint
                response = requests.get(f"{self.base_url}/manager/states/{pipeline_id}")
                if response.status_code == 200:
                    try:
                        state_data = response.json()
                        chunking_status = state_data.get('chunkingStatus', '')
                        video_summary_status = state_data.get('videoSummaryStatus', '')
                        
                        print(f"Pipeline status - Chunking: {chunking_status}, Summary: {video_summary_status}")
                        
                        # Check if processing is complete
                        # If summary is complete and exists, consider it ready even if chunking is still in progress
                        summary_text = state_data.get('summary', '').strip()
                        if (video_summary_status == 'complete' and summary_text):
                            print(f"Video {video_id} summary complete! (chunking may still be in progress)")
                            return True
                        elif (chunking_status == 'complete' and 
                              video_summary_status == 'complete' and 
                              summary_text):
                            print(f"Video {video_id} processing complete!")
                            return True
                        elif chunking_status == 'failed' or video_summary_status == 'failed':
                            print(f"Video {video_id} processing failed!")
                            return False
                            
                    except requests.exceptions.JSONDecodeError:
                        print(f"Invalid JSON response from pipeline status check")
                        # Continue waiting, might be processing
                
                time.sleep(60)
                print(f"Still waiting... ({i*60}s)")
                
            except Exception as e:
                print(f"Error checking video status: {str(e)}")
                time.sleep(60)
        
        print(f"Timeout waiting for video {video_id} processing")
        return False
    
    def create_qa_summary(self, video_id, question):
        """Create QA-focused summary for uploaded video using summary endpoint"""
        try:
            # Use summary endpoint with QA-focused prompts
            summary_payload = {
                "evam": {
                    "evamPipeline": "object_detection"
                },
                "sampling": {
                    "chunkDuration": 8,
                    "samplingFrame": 8,
                    "frameOverlap": 4,
                    "multiFrame": 12
                },
                "prompts": {
                    "framePrompt": f"The images are sequential frames of a video. Analyze the sequence of frames carefully and focus on answering this question: {question}. Provide detailed observations about relevant activities, objects, people, actions, and any details that would help answer the question.",
                    "summaryMapPrompt": f"You are provided with summaries of video segments. Your task is to generate a comprehensive analysis that answers this question: {question}. Based on the video segments below, provide a clear and detailed answer. Focus on: - Counting objects/people/actions if asked - Describing colors, activities, and interactions - Identifying temporal sequences and order of events - Noting any relevant details that help answer the question. Video Segments: %data%",
                    "summaryReducePrompt": f"You are provided with multiple video segment analyses. Combine them to provide a final answer to this question: {question}. Your response should: - Directly address the question asked - Provide specific details (numbers, colors, actions, etc.) - Be clear and concise - Include any temporal information if relevant. Video Analysis: %data%",
                    "summarySinglePrompt": f"Based on the video analysis below, provide a clear and direct answer to this question: {question}. Focus on the specific information requested and be precise in your response: %data%"
                },
                "videoId": video_id,
                "title": f"qa_{video_id}.mp4",
                "audio": {
                    "audioModel": "tiny.en"
                }
            }
            
            headers = {
                'Accept': 'application/json, text/plain, */*',
                'Content-Type': 'application/json'
            }
            
            response = requests.post(
                f"{self.base_url}/manager/summary",
                json=summary_payload,
                headers=headers,
                timeout=300
            )
            
            if response.status_code in [200, 201]:  # Accept both 200 and 201 status codes
                result = response.json()
                summary_pipeline_id = result.get('summaryPipelineId')
                if summary_pipeline_id:
                    print(f"Summary pipeline started for {video_id}: {summary_pipeline_id}")
                    # Store pipeline ID for status checking
                    self.uploaded_videos[video_id + '_pipeline'] = summary_pipeline_id
                    return summary_pipeline_id
                else:
                    print(f"No summaryPipelineId in response: {result}")
                    return None
            else:
                print(f"Failed to create embeddings: {response.status_code} {response.text}")
                return None
                
        except Exception as e:
            print(f"Error creating embeddings: {str(e)}")
            return False
    
    def search_video(self, query, tags=None):
        """Search videos using natural language query"""
        try:
            # Format query according to VSS API specification
            search_payload = {
                "query": query
            }
            if tags:
                search_payload["tags"] = tags
            
            response = requests.post(
                self.search_url,
                json=search_payload,
                timeout=60
            )
            
            if response.status_code in [200, 201]:
                return response.json()
            else:
                print(f"Search failed: {response.status_code} {response.text}")
                return None
                
        except Exception as e:
            print(f"Error searching: {str(e)}")
            return None

    def get_qa_summary(self, video_id):
        """Get the QA summary from completed pipeline"""
        try:
            pipeline_id = self.uploaded_videos.get(video_id + '_pipeline')
            if not pipeline_id:
                return None
            
            response = requests.get(f"{self.base_url}/manager/states/{pipeline_id}")
            if response.status_code == 200:
                state_data = response.json()
                return state_data.get('summary', '')
            return None
        except Exception as e:
            print(f"Error getting QA summary: {str(e)}")
            return None


def extract_answer_from_qa_summary(qa_summary, question, candidates):
    """
    Extract the best answer from QA-focused summary based on the question context
    """
    if not qa_summary or not qa_summary.strip():
        return 'A'  # Default fallback
    
    summary_text = qa_summary.lower()
    question_lower = question.lower()
    
    # For counting questions, look for numbers in the summary
    if 'count' in question_lower or 'how many' in question_lower:
        return extract_count_from_summary(qa_summary, candidates)
    
    # For color questions, look for color mentions
    if 'color' in question_lower or 'what color' in question_lower:
        return extract_color_from_summary(qa_summary, candidates)
    
    # For general questions, look for candidate matches in summary
    candidate_scores = []
    for idx, candidate in enumerate(candidates):
        candidate_lower = candidate.lower()
        # Count occurrences of candidate keywords in summary
        score = summary_text.count(candidate_lower)
        
        # Boost score if candidate appears near question-related keywords
        question_words = question_lower.split()
        for word in question_words:
            if len(word) > 3:  # Only consider meaningful words
                # Check if candidate and question word appear close together
                if word in summary_text and candidate_lower in summary_text:
                    score += 2
        
        candidate_scores.append((score, idx, candidate))
    
    # Sort by score and return highest scoring candidate
    candidate_scores.sort(reverse=True)
    if candidate_scores[0][0] > 0:  # If any candidate has a positive score
        return chr(ord('A') + candidate_scores[0][1])
    
    # Fallback to first option
    return 'A'


def extract_count_from_summary(summary, candidates):
    """Extract counting answer from QA summary"""
    # Look for numbers in the summary
    numbers = re.findall(r'\b(\d+)\b', summary)
    print(f"Debug extract_count: numbers found = {numbers}")
    print(f"Debug extract_count: candidates = {candidates}")
    
    if numbers:
        # Try each number found in summary
        for num_str in numbers:
            print(f"Debug extract_count: checking number '{num_str}'")
            # Match with candidates
            for idx, candidate in enumerate(candidates):
                print(f"Debug extract_count: checking candidate {idx} '{candidate}' - contains '{num_str}'? {num_str in candidate}")
                if num_str in candidate:
                    result = chr(ord('A') + idx)
                    print(f"Debug extract_count: returning {result} for number '{num_str}' in candidate '{candidate}'")
                    return result
    
    # If no direct number match, look for word numbers
    word_numbers = {
        'zero': '0', 'one': '1', 'two': '2', 'three': '3', 'four': '4',
        'five': '5', 'six': '6', 'seven': '7', 'eight': '8', 'nine': '9', 'ten': '10'
    }
    
    summary_lower = summary.lower()
    for word, digit in word_numbers.items():
        if word in summary_lower:
            for idx, candidate in enumerate(candidates):
                if digit in candidate:
                    return chr(ord('A') + idx)
    
    return 'A'


def extract_color_from_summary(summary, candidates):
    """Extract color answer from QA summary"""
    summary_lower = summary.lower()
    
    # Common colors to look for
    colors = ['red', 'blue', 'green', 'yellow', 'white', 'black', 'pink', 'orange', 'purple', 'brown', 'gray', 'grey']
    
    for color in colors:
        if color in summary_lower:
            for idx, candidate in enumerate(candidates):
                if color in candidate.lower():
                    return chr(ord('A') + idx)
    
    return 'A'


def extract_count_answer(results, candidates):
    """Extract counting answer from search results"""
    # Look through search results for temporal segments and count information
    total_occurrences = 0
    
    for result_batch in results:
        if 'results' in result_batch:
            for result in result_batch['results']:
                # Each result represents a video segment where the action was found
                # Count these segments as occurrences
                total_occurrences += 1
    
    # Match the count with available candidates
    count_str = str(total_occurrences)
    
    for idx, candidate in enumerate(candidates):
        if count_str in candidate:
            return chr(ord('A') + idx)
    
    # If exact count not found, find closest
    candidate_numbers = []
    for candidate in candidates:
        nums = re.findall(r'\b\d+\b', candidate)
        if nums:
            candidate_numbers.append(int(nums[0]))
    
    if candidate_numbers:
        closest_idx = min(range(len(candidate_numbers)), 
                         key=lambda i: abs(candidate_numbers[i] - total_occurrences))
        return chr(ord('A') + closest_idx)
    
    return 'A'


def check_ans(pred, gt):
    flag = False

    index=gt.index("(")
    index2=gt.index(")")
    gt_option=gt[index+1:index2]

    if ")" in pred:
        index3=pred.index(")")
        pred=pred[index3-1:index3]

    if pred==gt_option:
        flag=True

    return flag


def main():
    # Configuration
    VSS_BASE_URL = "http://localhost:12345"  # Update with your VSS URL
    
    # Optional: Provide file containing pipeline ID mappings
    # Set to None to run normal upload+summary workflow
    PIPELINE_MAPPINGS_FILE = "pipeline_mappings.txt"  # or "pipeline_mappings.json"
    # PIPELINE_MAPPINGS_FILE = None  # Uncomment for normal workflow
    
    data_list = {
        "count": ("4_count.json", f"/home/intel/mkumari/video-accuracy/MLVU/videos/count", "video"),
        # Add other task types as needed
    }
   
    data_dir = f"/home/intel/mkumari/video-accuracy/MLVU/data"
    save_path = f"./test_vss_choice"
    result_path = f"bench_vss.json"

    # Initialize VSS processor
    vss_processor = VSSVideoProcessor(VSS_BASE_URL)
    
    # Load pipeline mappings if provided
    if PIPELINE_MAPPINGS_FILE:
        vss_processor.load_pipeline_mappings(PIPELINE_MAPPINGS_FILE)
        print(f"Debug: uploaded_videos after loading mappings: {vss_processor.uploaded_videos}")
    
    # Load dataset
    dataset = MLVU(data_dir, data_list)
    print(f"Loaded {len(dataset)} test cases")

    correct = 0
    total = 0
    res_list = []
    acc_dict = {}
    
    for example in tqdm(dataset):
        task_type = example['task_type']
        if task_type not in acc_dict:
            acc_dict[task_type] = [0, 0]  # correct, total
        acc_dict[task_type][1] += 1
        total += 1
        
        video_path = example["video"]
        question = example["question"]
        candidates = re.findall(r'\([A-D]\) (.+)', question)
        search_results = None  # Initialize to avoid UnboundLocalError
        
        print(f"\nProcessing: {os.path.basename(video_path)}")
        print(f"Question: {question.split('Options:')[0].strip()}")
        
        # Check if we have pipeline ID for this video (skip upload/summary)
        if vss_processor.has_pipeline_id(video_path):
            video_id = vss_processor.uploaded_videos.get(video_path)
            pipeline_id = vss_processor.uploaded_videos.get(video_id + '_pipeline')
            print(f"Found existing pipeline {pipeline_id} for video")
            print("Skipping upload and summary - using existing pipeline")
            
            # Check if pipeline is complete, if not wait for it
            processing_complete = vss_processor._wait_for_video_processing(video_id)
        else:
            # Normal workflow: upload + summary + wait
            print("No existing pipeline found - starting upload and summary")
            
            # Step 1: Upload video to VSS (if not already uploaded)
            video_id = vss_processor.upload_video(video_path)
            
            if video_id is None:
                print(f"Failed to upload video: {video_path}")
                pred = "A"  # Default fallback
                processing_complete = False
            else:
                # Step 2: Create QA-focused summary (returns pipeline_id)
                question_text = question.split('Options:')[0].replace('Question:', '').strip()
                pipeline_id = vss_processor.create_qa_summary(video_id, question_text)
                
                if pipeline_id:
                    # Step 3: Wait for pipeline processing to complete
                    processing_complete = vss_processor._wait_for_video_processing(video_id)
                else:
                    print(f"Failed to start summary pipeline for {video_id}")
                    processing_complete = False
        
        if processing_complete and video_id:
            # Step 4: Get QA summary from completed pipeline
            qa_summary = vss_processor.get_qa_summary(video_id)
            
            if qa_summary:
                print(f"QA Summary: {qa_summary[:200]}...") # Show first 200 chars
                
                # Step 5: Extract answer from QA summary
                question_text = question.split('Options:')[0].replace('Question:', '').strip()
                pred = extract_answer_from_qa_summary(qa_summary, question_text, candidates)
            else:
                print(f"No QA summary available for {video_id}")
                pred = "A"  # Default fallback
        else:
            print(f"Video processing incomplete or failed")
            pred = "A"  # Default fallback
        
        gt = example['answer']
        
        res_list.append({
            'pred': pred,
            'gt': gt,
            'question': question,
            'question_type': task_type,
            'video': video_path,
            'video_id': video_id,
            'search_results': search_results
        })
        
        if check_ans(pred=pred, gt=gt):
            acc_dict[task_type][0] += 1
            correct += 1
            
        print(f"Predicted: {pred}, Ground Truth: {gt}")
        print(f"Correct: {check_ans(pred=pred, gt=gt)}")
        print(f"Task Acc: {acc_dict[task_type][0] / acc_dict[task_type][1] * 100:.2f}%")
        print('-' * 50)

    # Save results
    with open(f"{save_path}.json", "w") as f:
        json.dump({
            "acc_dict": acc_dict,
            "res_list": res_list
        }, f, indent=2)

    # Calculate final accuracy
    final_res = dict()
    total_acc = 0
    idx = 0
    for k, v in acc_dict.items():
        idx += 1
        final_res[k] = v[0] / v[1] * 100  
        total_acc += final_res[k]
    final_res['Avg'] = total_acc / idx 
    
    print("\n" + "="*50)
    print("FINAL RESULTS:")
    print(final_res)
    print("="*50)

    with open(result_path, "w") as f:
        json.dump(final_res, f, indent=2)


if __name__ == '__main__':
    main()
