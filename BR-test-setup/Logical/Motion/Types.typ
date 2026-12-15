
TYPE
	MAIN_STATES : 
		(
		STATE_PREINIT := 0,
		STATE_INIT_MOTOR_POWER := 10,
		STATE_INIT_MOTOR_HOMING := 11,
		STATE_INIT_MOTOR_AUTOTUNE_START := 12,
		STATE_INIT_MOTOR_AUTOTUNE_RUN := 13,
		STATE_INIT_MOTOR_AUTOTUNE_END := 14,
		STATE_INIT_CAMERA := 17,
		STATE_IDLE := 20,
		STATE_MOVE := 30,
		STATE_MOVE_WAIT := 35,
		STATE_CAPTURE := 40,
		STATE_CAPTURING := 45,
		STATE_CAPTURE_WAIT := 47,
		STATE_DONE := 60
		);
	MODE : 
		(
		MODE_STILL_IMAGING := 0,
		MODE_CONTINUOUS := 10
		);
	Settings : 	STRUCT 
		mode : MODE := MODE_CONTINUOUS;
		doAutotune : BOOL := FALSE;
		enableMotor : BOOL := TRUE;
		enableCamera : BOOL := TRUE;
		modeContinuous : Settings_mode_continuous;
		modeStillImaging : Settings_mode_still_imaging;
		maxVelocity : REAL := 200;
	END_STRUCT;
	Settings_mode_continuous : 	STRUCT 
		useTimer : BOOL := FALSE;
		timeBetweenImaging : TIME := T#500ms;
	END_STRUCT;
	Settings_mode_still_imaging : 	STRUCT 
		timeMotorRun : TIME := T#2s;
		timeMotorWait : TIME := T#300ms;
	END_STRUCT;
END_TYPE
