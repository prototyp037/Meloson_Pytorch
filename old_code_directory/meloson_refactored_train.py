
import os

#os.system("pip3 install pandas")
#os.system("pip3 install pretty_midi")
#os.system("pip3 install matplotlib")
#os.system("pip3 install keras_nlp --no-deps")
#os.system("pip3 install keras_hub --no-deps")

# import fluidsynth
import glob
import numpy as np
import pathlib
import pandas as pd
import pretty_midi

# import seaborn as sns
import tensorflow as tf
import keras_nlp
import keras

# from IPython import display
from matplotlib import pyplot as plt
from typing import Optional
import zipfile
import requests

import platform

import random

import gc

import collections


seed = 42
tf.random.set_seed(seed)
np.random.seed(seed)

# Sampling rate for audio playback
_SAMPLING_RATE = 16000


max_time_shift_steps=100


os.environ['TF_CPP_MIN_LOG_LEVEL'] = '0'

if os.name=="nt":
    PATH_DIRECTORY_OS_DIVIDER="\\"
    MIDI_DATASET_DIRECTORY="C:\\Users\\037co\\Desktop\\MyStuff\\transformers\\datasets"
    batch_size=512
    epochs=1024

elif platform.system() == "Darwin":
    #os is mac
    PATH_DIRECTORY_OS_DIVIDER="/"
    MIDI_DATASET_DIRECTORY="/Users/gordonkim/Desktop/myStuff/ML_directory/transformers/"
    epochs=8
    batch_size=64
    sequence_length=256
    DATSET_FILE_SIZE=10




else:

    #CHECK HERE

    #change: we're only using the maestro dataset for now
    PATH_DIRECTORY_OS_DIVIDER="/"
    MIDI_DATASET_DIRECTORY="/home/gordon/Desktop/vastai/datasets/"
    DATASET_URL="https://storage.googleapis.com/magentadata/datasets/maestro/v2.0.0/maestro-v2.0.0-midi.zip"
    #ZIP_FILE_PATH = os.path.join("~/Meloson_Train/datasets", "maestro-v2.0.0-midi.zip")

filenames=[]
for root, dirs, files in os.walk(MIDI_DATASET_DIRECTORY):
        for file in files:
            if file.endswith(".mid") or file.endswith(".midi"):
                filenames.append(os.path.join(root, file))


test_filenames=[]
for root, dirs, files in os.walk("/home/gordon/Desktop/vastai/fun_datasets"):
        for file in files:
            if file.endswith(".mid") or file.endswith(".midi"):
                test_filenames.append(os.path.join(root, file))


#ensure to use tensorflow backend
os.environ["KERAS_BACKEND"] = "tensorflow"


#allow GPU memory growth
physical_devices = tf.config.list_physical_devices('GPU')

print(physical_devices)

for gpu in physical_devices:
    tf.config.experimental.set_memory_growth(gpu, True)


#USING MIXED PRECISION

from tensorflow.keras.mixed_precision import set_global_policy, Policy
policy = Policy('mixed_float16')  # Set mixed precision policy
set_global_policy(policy)

print(f"Mixed precision policy: {tf.keras.mixed_precision.global_policy()}")


def sequence_to_midi(id_sequence, id_to_event, output_file_path):
    import pretty_midi

    # Constants
    STEPS_PER_SECOND = 100  # Must match the encoding steps per second
    VELOCITY_BINS = 32
    MAX_VELOCITY = 127

    # De-quantization function
    def dequantize_velocity(velocity_bin):
        velocity = int((velocity_bin / (VELOCITY_BINS - 1)) * MAX_VELOCITY)
        return velocity

    # Initialize PrettyMIDI object and instrument
    midi = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)  # Acoustic Grand Piano

    # Initialize variables
    current_time = 0  # in steps
    current_velocity = 64  # Default velocity
    active_notes = {}  # {pitch: (start_time_in_steps, velocity_at_note_on)}

    # Iterate over the event sequence
    for event_id in id_sequence:
        event = id_to_event[event_id]
        event_type = event['type']

        if event_type == 'note_on':
            pitch = event['pitch']
            # Check if the note is already active
            if pitch in active_notes:
                # End the previous note
                start_time, velocity = active_notes[pitch]
                end_time = current_time
                duration = end_time - start_time
                if duration > 0:
                    note = pretty_midi.Note(
                        velocity=velocity,
                        pitch=pitch,
                        start=start_time / STEPS_PER_SECOND,
                        end=end_time / STEPS_PER_SECOND
                    )
                    instrument.notes.append(note)
                del active_notes[pitch]
            # Start a new note with the current velocity
            active_notes[pitch] = (current_time, current_velocity)

        elif event_type == 'note_off':
            pitch = event['pitch']
            if pitch in active_notes:
                start_time, velocity = active_notes[pitch]
                end_time = current_time
                duration = end_time - start_time
                if duration > 0:
                    note = pretty_midi.Note(
                        velocity=velocity,
                        pitch=pitch,
                        start=start_time / STEPS_PER_SECOND,
                        end=end_time / STEPS_PER_SECOND
                    )
                    instrument.notes.append(note)
                del active_notes[pitch]
            else:
                # Handle note_off without prior note_on
                pass

        elif event_type == 'time_shift':
            steps = event['steps']
            current_time += steps

        elif event_type == 'velocity':
            # De-quantize the velocity bin back to MIDI velocity
            velocity_bin = event['value']
            current_velocity = dequantize_velocity(velocity_bin)
            current_velocity = max(0, min(current_velocity, MAX_VELOCITY))

    # After processing all events, close any remaining active notes
    for pitch, (start_time, velocity) in active_notes.items():
        end_time = current_time
        duration = end_time - start_time
        if duration > 0:
            note = pretty_midi.Note(
                velocity=velocity,
                pitch=pitch,
                start=start_time / STEPS_PER_SECOND,
                end=end_time / STEPS_PER_SECOND
            )
            instrument.notes.append(note)
    active_notes.clear()

    # Add the instrument to the PrettyMIDI object
    midi.instruments.append(instrument)

    # Write the PrettyMIDI object to a MIDI file
    midi.write(output_file_path)


def notes_to_events(midi_file, pitch_shift=0, velocity_shift=0, time_scale=1.0):
    """
    Preprocesses a MIDI file and converts it into a sequence of events.
    When multiple piano instruments are present, any note from a non–instrument 0 source
    will have its velocity overridden by the most recently quantized velocity from instrument 0
    for that same pitch, thereby ensuring that all notes adhere to instrument 0's velocity profile.

    Parameters:
        midi_file (str): Path to the MIDI file.
        pitch_shift (int): Shift in pitch (positive or negative).
        velocity_shift (int): Shift in velocity (positive or negative).
        time_scale (float): Scaling factor for time.

    Returns:
        List[dict]: A list of event dictionaries.
    """
    assert time_scale > 0, "Time scale must be positive"

    import pretty_midi
    pm = pretty_midi.PrettyMIDI(midi_file)

    # Collect all piano instruments (programs 0 to 7).
    piano_instruments = [inst for inst in pm.instruments if not inst.is_drum and 0 <= inst.program <= 7]
    if not piano_instruments:
        raise ValueError("No piano instruments found in this MIDI file.")

    # Tag notes from instrument 0 (primary) with an identifier 0; tag others with 1.
    inst0_notes = [(note, 0) for note in piano_instruments[0].notes]
    other_notes = []
    for inst in piano_instruments[1:]:
        for note in inst.notes:
            other_notes.append((note, 1))

    # Filter out notes from other instruments that overlap with any note from instrument 0 (for the same pitch).
    filtered_other_notes = []
    for note, inst_id in other_notes:
        keep = True
        for note0, _ in inst0_notes:
            if note.pitch == note0.pitch:
                # Overlap is determined if note.start < note0.end and note0.start < note.end.
                if note.start < note0.end and note0.start < note.end:
                    keep = False
                    break
        if keep:
            filtered_other_notes.append((note, inst_id))

    # Combine the instrument 0 notes with the filtered notes from other instruments.
    all_notes = inst0_notes + filtered_other_notes

    # Sort all notes by their start time and pitch.
    sorted_notes = sorted(all_notes, key=lambda x: (x[0].start, x[0].pitch))

    # Constants for quantization.
    STEPS_PER_SECOND = 100  # Must match the encoding steps per second.
    MAX_SHIFT_STEPS = max_time_shift_steps  # Should be 100 as defined.
    VELOCITY_BINS = 32
    MAX_VELOCITY = 127

    # Helper functions.
    def quantize_time_augmented(t):
        scaled_time = t * time_scale
        return int(round(scaled_time * STEPS_PER_SECOND))

    def quantize_velocity_augmented(v):
        shifted_velocity = v + velocity_shift  # Apply the velocity shift.
        clamped_velocity = max(0, min(shifted_velocity, MAX_VELOCITY))
        velocity_bin = int((clamped_velocity / MAX_VELOCITY) * (VELOCITY_BINS - 1))
        return int((velocity_bin / (VELOCITY_BINS - 1)) * MAX_VELOCITY)

    # This dictionary will track, per pitch, the latest quantized velocity from instrument 0.
    latest_inst0_velocity = {}  # key: adjusted_pitch, value: quantized velocity
    event_list = []

    # Process each note, overriding the velocity for non–instrument 0 notes if available.
    for (note, inst_id) in sorted_notes:
        # Adjust the pitch according to the given shift.
        adjusted_pitch = max(0, min(note.pitch + pitch_shift, 127))
        start_step = quantize_time_augmented(note.start)
        end_step = quantize_time_augmented(note.end)
        # Ensure at least one time step for the note duration.
        if end_step <= start_step:
            end_step = start_step + 1
        # Quantize the note's velocity.
        quant_velocity = quantize_velocity_augmented(note.velocity)
        if inst_id == 0:
            # For instrument 0, record its quantized velocity for the given pitch.
            latest_inst0_velocity[adjusted_pitch] = quant_velocity
            effective_velocity = quant_velocity
        else:
            # For notes from other instruments, use the instrument 0 velocity if available.
            if adjusted_pitch in latest_inst0_velocity:
                effective_velocity = latest_inst0_velocity[adjusted_pitch]
            else:
                effective_velocity = quant_velocity
        # Append the note-on and note-off events with the effective (possibly overridden) velocity.
        event_list.append({
            'time': start_step,
            'type': 'note_on',
            'pitch': adjusted_pitch,
            'velocity': effective_velocity
        })
        event_list.append({
            'time': end_step,
            'type': 'note_off',
            'pitch': adjusted_pitch
        })

    # Define an order so that note_off events precede note_on events at the same time.
    event_order = {'note_off': 0, 'note_on': 1}
    event_list.sort(key=lambda e: (e['time'], event_order[e['type']], e['pitch']))

    # Build the final event list, inserting time-shift and velocity events.
    current_step = 0
    current_velocity = None  # No velocity is active initially.
    events = []
    for event in event_list:
        if event['time'] > current_step:
            shift_steps = event['time'] - current_step
            while shift_steps > 0:
                time_shift = min(shift_steps, MAX_SHIFT_STEPS)
                events.append({'type': 'time_shift', 'steps': time_shift})
                shift_steps -= time_shift
            current_step = event['time']
        if event['type'] == 'note_on':
            if event['velocity'] != current_velocity:
                events.append({'type': 'velocity', 'value': event['velocity']})
                current_velocity = event['velocity']
            events.append({'type': 'note_on', 'pitch': event['pitch']})
        elif event['type'] == 'note_off':
            events.append({'type': 'note_off', 'pitch': event['pitch']})
    return events



def create_event_vocabulary():
    # Constants (ensure they match those used in notes_to_events)
    NUM_PITCHES = 128  # MIDI pitches range from 0 to 127
    MAX_SHIFT_STEPS = max_time_shift_steps  # Maximum time shift steps
    VELOCITY_BINS = 32
    MAX_VELOCITY = 127

    # Initialize vocabulary dictionaries
    event_to_id = {'PAD': 0}
    id_to_event = {0: {'type': 'PAD'}}
    current_id = 1  # Start from 1, reserve 0 for padding token

    # Note-on events
    for pitch in range(NUM_PITCHES):
        event = f'note_on_{pitch}'
        event_to_id[event] = current_id
        id_to_event[current_id] = {'type': 'note_on', 'pitch': pitch}
        current_id += 1

    # Note-off events
    for pitch in range(NUM_PITCHES):
        event = f'note_off_{pitch}'
        event_to_id[event] = current_id
        id_to_event[current_id] = {'type': 'note_off', 'pitch': pitch}
        current_id += 1

    # Time-shift events
    for shift in range(1, MAX_SHIFT_STEPS + 1):
        event = f'time_shift_{shift}'
        event_to_id[event] = current_id
        id_to_event[current_id] = {'type': 'time_shift', 'steps': shift}
        current_id += 1

    # Velocity events
    velocity_values = [int((i / (VELOCITY_BINS - 1)) * MAX_VELOCITY) for i in range(VELOCITY_BINS)]
    for velocity in velocity_values:
        event = f'velocity_{velocity}'
        event_to_id[event] = current_id
        id_to_event[current_id] = {'type': 'velocity', 'value': velocity}
        current_id += 1

    #add extra events for future use

    extra_event_num=11#this kinda messes things up, so i will comment it out for now, the inference gets really bad

    """for i in range(extra_event_num):
        event = f'extra_event_{i}'
        event_to_id[event] = current_id
        id_to_event[current_id] = {'type': 'extra', 'value': i}
        current_id += 1"""

    return event_to_id, id_to_event


def events_to_sequence(events, event_to_id):
    NUM_PITCHES = 128  # MIDI pitches range from 0 to 127
    MAX_SHIFT_STEPS = max_time_shift_steps  # Maximum time shift steps
    VELOCITY_BINS = 32
    MAX_VELOCITY = 127
    sequence = []
    for event in events:
        if event['type'] == 'note_on':
            event_id = event_to_id[f"note_on_{event['pitch']}"]
            sequence.append(event_id)
        elif event['type'] == 'note_off':
            event_id = event_to_id[f"note_off_{event['pitch']}"]
            sequence.append(event_id)
        elif event['type'] == 'time_shift':
            # Break down large time shifts if necessary
            shift_steps = event['steps']
            while shift_steps > 0:
                shift = min(shift_steps, MAX_SHIFT_STEPS)
                event_id = event_to_id[f"time_shift_{shift}"]
                sequence.append(event_id)
                shift_steps -= shift
        elif event['type'] == 'velocity':
            event_id = event_to_id[f"velocity_{event['value']}"]
            sequence.append(event_id)
    return sequence



event_to_id, id_to_event = create_event_vocabulary()



# Define a helper function to determine if a sequence is predominantly rests.
def has_excessive_rests(sequence, threshold=20):
    """
    Inspects a sequence of event IDs to ascertain if there are more than
    'threshold' consecutive time_shift events with a step value of 100.

    Args:
        sequence (list or np.array): A sequence of event IDs.
        threshold (int): The maximum allowable number of consecutive rests.

    Returns:
        bool: True if the sequence exceeds the threshold of consecutive rests; False otherwise.
    """
    consecutive_rest_count = 0
    for event_id in sequence:
        # Retrieve the event dictionary using the global mapping
        event = id_to_event[event_id]
        # Check if the event is a time_shift with a step value equal to 100.
        if event['type'] == 'time_shift' and event.get('steps', 0) == 100:
            consecutive_rest_count += 1
            if consecutive_rest_count >= threshold:
                print(f"Excessive rests detected: {consecutive_rest_count}")
                return True  # Excessive rests detected.
        else:
            consecutive_rest_count = 0  # Reset the count if any musical event occurs.
    return False



def test_data_augmentation(original_midi_path, pitch_shift, velocity_shift, time_scale, output_midi_path):
    """
    Loads a MIDI, applies augmentation, and saves it as a new file.
    """
    events = notes_to_events(
        original_midi_path,
        pitch_shift=pitch_shift,
        velocity_shift=velocity_shift,
        time_scale=time_scale
    )
    seq = events_to_sequence(events, event_to_id)
    sequence_to_midi(seq, id_to_event, output_midi_path)
    print(f"Augmented MIDI saved to {output_midi_path}")

def test_preprocessing(original_midi_path,output_midi_path):
    #test the data preprocessing pipeline, encode the midi file into events and back into the midi file
    events = notes_to_events(original_midi_path, pitch_shift=-4, velocity_shift=3, time_scale=0.9)
    for event in events:
        print(event)
    seq = events_to_sequence(events, event_to_id)
    sequence_to_midi(seq, id_to_event, output_midi_path)
    print(f"Preprocessed MIDI saved to {output_midi_path}")

def test_excessive_rests_in_directory(directory, rest_threshold=20):
    """
    Traverses all MIDI files in the specified directory (and its subdirectories),
    converts them into event sequences, and prints out the filenames that are
    rejected due to excessive consecutive rests.

    Args:
        directory (str): Path to the directory containing MIDI files.
        rest_threshold (int): Maximum allowed consecutive time_shift_100 events.
    """
    # List to store rejected files for further inspection if needed.
    rejected_files = []

    # Walk through the directory to find MIDI files.
    for root, _, files in os.walk(directory):
        for file in files:
            if file.lower().endswith(('.mid', '.midi')):
                filepath = os.path.join(root, file)
                try:
                    # Process the MIDI file into event dictionaries.
                    events = notes_to_events(filepath, pitch_shift=0, velocity_shift=0, time_scale=1.0)
                    # Convert the events into a sequence of token IDs.
                    sequence = events_to_sequence(events, event_to_id)
                    # Convert to a NumPy array if needed.
                    sequence = np.array(sequence, dtype=np.int32)

                    # Check if the sequence has excessive rests.
                    if has_excessive_rests(sequence.tolist(), threshold=rest_threshold):
                        print(f"Rejected (excessive rests): {filepath}")
                        rejected_files.append(filepath)
                    else:
                        print(f"Accepted: {filepath}")

                except Exception as e:
                    # If processing fails, print the error and skip the file.
                    print(f"Error processing {filepath}: {e}")

    print("\nSummary:")
    print(f"Total files processed: {len(rejected_files)} rejected out of files found in directory '{directory}'.")
    print("Rejected files:")
    for file in rejected_files:
        print(file)


    return rejected_files


#test_excessive_rests_in_directory("/Users/gordonkim/Downloads/adl-piano-midi/Country/Country",rest_threshold=20)




#test_preprocessing("/Users/gordonkim/Downloads/adl-piano-midi/Electronic/Deep Disco/Carol Douglas/Dancing Queen.mid", output_midi_path="/Users/gordonkim/Downloads/test_track_augmented.midi")

#print("Test processing done")
#exit()


#test_data_augmentation("/Users/gordonkim/Downloads/test_track.midi", pitch_shift=6, velocity_shift=-3, time_scale=(0.8), output_midi_path="/Users/gordonkim/Downloads/test_track_augmented.midi")
#data augmentation appears to be working; however, be wary of long notes, there may be unforseen error in the note handling


"""
#preprocess a sample midi file
processed_events = notes_to_events(filenames[0], pitch_shift=7, velocity_shift=64, time_scale=0.75)
print(len(filenames))
filenames
for event in processed_events[:120]:
    print(event)
print(type(processed_events))
#print(id_to_event)
#print(type(id_to_event))
preprocessed_midi, _ = events_to_sequence(processed_events, event_to_id)

sequence_to_midi(preprocessed_midi, id_to_event, "/Users/gordonkim/Desktop/myStuff/ML_directory/transformers/debug_dataset/ballade4_reconstructed.mid")

#working to this point"""




#we are walking into the scary territory of creating a tf.data.Dataset processing steps

def data_generator(filenames, event_to_id, seq_length=1024, step_size=1,
                   random_start=True, random_start_range=1024, augment_data=True,
                   rest_threshold=20):
    """
    Generator function that processes MIDI files and yields input-target pairs.
    Sequences with excessive consecutive rests are skipped.

    Args:
        filenames (list): List of MIDI file paths.
        event_to_id (dict): Vocabulary mapping events to unique IDs.
        seq_length (int): Length of each input sequence.
        step_size (int): Step size for the sliding window.
        random_start (bool): Whether to start the sliding window at a random index.
        random_start_range (int): Range for random starting index.
        augment_data (bool): Whether to apply data augmentation.
        rest_threshold (int): Maximum allowed consecutive time_shift events of 100.

    Yields:
        Tuple[np.ndarray, np.ndarray]: Input and target sequences.
    """
    for filename in filenames:
        try:
            # Apply data augmentation parameters if enabled.
            if augment_data:
                pitch_shift = random.randint(-11, 11)
                velocity_shift = random.randint(-7, 7)
                time_scale = random.uniform(0.90, 1.12)
            else:
                pitch_shift = 0
                velocity_shift = 0
                time_scale = 1.0

            events = notes_to_events(filename, pitch_shift=pitch_shift,
                                     velocity_shift=velocity_shift, time_scale=time_scale)
            # Encode events to a sequence of IDs.
            sequence = events_to_sequence(events, event_to_id)
            sequence = np.array(sequence, dtype=np.int32)

            if len(sequence) <= seq_length:
                continue  # Skip sequences that are too short.

            # Determine the starting index of the sliding window.
            if random_start:
                max_start = min(random_start_range, len(sequence) - seq_length - 1)
                start_idx = 0 if max_start <= 0 else np.random.randint(0, max_start)
            else:
                start_idx = 0

            # Calculate how many sequences can be yielded from this file.
            num_sequences = (len(sequence) - seq_length - start_idx) // step_size

            for i in range(num_sequences):
                input_seq = sequence[start_idx + i * step_size : start_idx + i * step_size + seq_length]
                target_seq = sequence[start_idx + i * step_size + 1 : start_idx + i * step_size + seq_length + 1]

                # Check whether the input sequence contains excessive consecutive rests.
                if has_excessive_rests(input_seq.tolist(), threshold=rest_threshold):
                    # Skip this sequence if it is predominantly rests.
                    continue

                yield input_seq, target_seq

        except Exception as e:
            print(f"Error processing file {filename}: {e}")
            continue  # Skip files that cause errors.

def create_tf_dataset(filenames, event_to_id, batch_size=64, seq_length=128, step_size=1, random_start=True, random_start_range=1024, augment_data=True, shuffle_buffer=1000000):
    """
    Creates a TensorFlow dataset from MIDI filenames.

    Args:
        filenames (list): List of MIDI file paths.
        event_to_id (dict): Vocabulary mapping events to unique IDs.
        batch_size (int): Batch size.
        seq_length (int): Length of each input sequence.
        step_size (int): Step size for the sliding window.
        random_start (bool): Whether to start the sliding window at a random index.
        random_start_range (int): Range for random starting index.

    Returns:
        tf.data.Dataset: TensorFlow dataset ready for training.
    """
    # Define the generator
    generator = lambda: data_generator(filenames, event_to_id, seq_length, step_size, random_start, random_start_range, augment_data=augment_data, rest_threshold=21)

    # Define output signature
    output_signature = (
        tf.TensorSpec(shape=(seq_length,), dtype=tf.int32),
        tf.TensorSpec(shape=(seq_length,), dtype=tf.int32)
    )

    # Create the dataset from the generator
    dataset = tf.data.Dataset.from_generator(
        generator,
        output_signature=output_signature
    )

    # Map to include padding masks
    dataset = dataset.map(
        lambda x, y: (
            {
                'token_ids': x,
                'padding_mask': tf.ones_like(x, dtype=tf.int32)
            },
            y
        ),
        num_parallel_calls=tf.data.AUTOTUNE
    )

    # Shuffle, batch, and prefetch
    dataset = dataset.shuffle(buffer_size=shuffle_buffer, reshuffle_each_iteration=True)
    dataset = dataset.batch(batch_size, drop_remainder=True)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset

#yeah i mean i guess it works


#a little bit scarier: creating the transformer model

layers = tf.keras.layers





gpt2_backbone = keras_nlp.models.GPT2Backbone(
    vocabulary_size=len(event_to_id),
    num_layers=24,
    num_heads=16,
    hidden_dim=768,
    intermediate_dim=5120,
    dropout=0.1,
    max_sequence_length=1024

)


#CHECK HERE


load_new_model=False

change_optimizer=True

retraining=True

if load_new_model==True:


    gpt2_causal_lm = keras_nlp.models.GPT2CausalLM(backbone=gpt2_backbone)


    loss_function = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    optimizer = tf.keras.optimizers.AdamW(learning_rate=8e-5, weight_decay=1e-4, beta_1=0.9, beta_2=0.999, epsilon=1e-7)
    gpt2_causal_lm.compile(loss=loss_function, optimizer=optimizer, metrics=['accuracy'])
    gpt2_causal_lm.summary()



#train da model!!!

epochs=999999
if retraining==True:
    gpt2_causal_lm=tf.keras.models.load_model("meloson_gpt2.keras")


if change_optimizer:

    loss_function = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    optimizer = tf.keras.optimizers.AdamW(learning_rate=3e-5, weight_decay=1e-4, beta_1=0.9, beta_2=0.999, epsilon=1e-7)
    gpt2_causal_lm.compile(loss=loss_function, optimizer=optimizer, metrics=['accuracy'])


for i in range(epochs):

    random.seed(np.random.randint(0, 10000))

    random.shuffle(filenames)
    random.shuffle(filenames)
    random.shuffle(filenames)


    print(f"Training files: {len(filenames)}")
    print(f"Testing files: {len(test_filenames)}")

    #we have to use batch size of 1 because my potato GPU can't handle anything bigger than 1
    train_dataset = create_tf_dataset(
        filenames=filenames,
        event_to_id=event_to_id,
        batch_size=1,
        seq_length=1024,
        step_size=768,
        random_start=True,
        random_start_range=1024,
        augment_data=True,
        shuffle_buffer=700000
    )

    val_dataset = create_tf_dataset(
        filenames=test_filenames,
        event_to_id=event_to_id,
        batch_size=1,
        seq_length=1024,
        step_size=768,
        random_start=True,
        random_start_range=1024,
        augment_data=False,
        shuffle_buffer=1000
    )

    for batch in train_dataset.take(1):
        inputs, targets = batch
        print(inputs)
        print(targets)
        break


    gpt2_causal_lm.fit(train_dataset, epochs=1, validation_data=val_dataset, validation_steps=5000)
    gpt2_causal_lm.save("meloson_gpt2.keras")

#there are around 1 million steps ish


