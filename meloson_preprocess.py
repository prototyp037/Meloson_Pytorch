import os
import numpy as np
import random
import pretty_midi

max_time_shift_steps = 100

def sequence_to_midi(id_sequence, id_to_event, output_file_path):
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
    _, id_to_event = create_event_vocabulary()
    
    for event_id in sequence:
        # Retrieve the event dictionary using the global mapping
        event = id_to_event[event_id]
        # Check if the event is a time_shift with a step value equal to 100.
        if event['type'] == 'time_shift' and event.get('steps', 0) == 100:
            consecutive_rest_count += 1
            if consecutive_rest_count >= threshold:
                return True  # Excessive rests detected.
        else:
            consecutive_rest_count = 0  # Reset the count if any musical event occurs.
    return False