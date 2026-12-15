
PROGRAM _INIT
	MC_BR_ReadCyclicPosition_0(Axis := ADR(gAxis_1) , Enable := TRUE , ValueSource := mcVALUE_ACTUAL );
//	MC_BR_ProcessParID_AcpAx_0.Axis := ADR(gAxis_1);
//	MC_BR_ProcessParID_AcpAx_0.DataAddress := ADR(ProccessParID);
//	MC_BR_ProcessParID_AcpAx_0.NumberOfParIDs := 1;
//	MC_BR_ProcessParID_AcpAx_0.Mode := mcACPAX_PARID_SET;
//	MC_BR_ProcessParID_AcpAx_0();
	
	(*MC_Home_0(Axis :=ADR(gAxis_1) , Execute :=TRUE , Position :=0 , HomingMode :=1 );*)
	fbMotor.Acceleration := 1000.0;
	fbMotor.Deceleration := 1000.0;
	fbMotor.AutoTuneMode := mcAXIS_TUNE_SPEED;
	fbMotor.AutoTuneOrientation := mcACPAX_ORIENTATION_HORIZONTAL;
	fbMotor.AutoTuneMaxCurrentPercent := 100.0;
	fbMotor.AutoTuneMaxDistance := 10.0;
	fbMotor.AutoTuneMaxPositionError := 20.0;
	fbMotor.AutoTuneSaveControllerSettings := FALSE;

	gCameraExposureTime := 30000;
	gCameraGainLevel := 1;
	gCameraFlashColor := 0;//99;
	gCameraFlashSegment := 5; // 1*1 + 2*0 + 4*1 + 8*0
	setting.maxVelocity := 100;

	timer.PT := setting.modeStillImaging.timeMotorWait;
	timer.IN := FALSE;


END_PROGRAM

PROGRAM _CYCLIC
	CASE state OF
		STATE_PREINIT:
			state := GoToState(STATE_INIT_MOTOR_POWER, setting.enableMotor, setting.enableCamera, STATE_INIT_MOTOR_POWER, STATE_INIT_CAMERA, STATE_IDLE);
		STATE_INIT_MOTOR_POWER:
			fbMotor.initMotor := TRUE;
			IF fbMotor.motorIsReady THEN
				state := GoToState(STATE_INIT_CAMERA, setting.enableMotor, setting.enableCamera, STATE_IDLE, STATE_INIT_CAMERA, STATE_IDLE);
			END_IF;

		STATE_INIT_CAMERA:
			fbCamera.initCam := TRUE;
			IF fbCamera.camIsReady THEN
				state := STATE_IDLE;
			END_IF;

		STATE_IDLE:
			IF run THEN
				state := GoToState(STATE_MOVE, setting.enableMotor, setting.enableCamera, STATE_MOVE, STATE_CAPTURE, STATE_DONE);
				IF state = STATE_MOVE THEN
					timer.IN := FALSE;
					timer.PT := setting.modeStillImaging.timeMotorRun;
				END_IF;

			END_IF;

		STATE_MOVE:
			fbMotor.bMoveVelocity := TRUE; // start motor
			IF fbMotor.bError THEN
				fbMotor.bMoveVelocity := FALSE; // this stops the motor
				run := FALSE;
				state := STATE_DONE;

			ELSIF setting.mode = MODE_STILL_IMAGING THEN
				timer.IN := TRUE;
				IF timer.Q THEN
					timer.IN := FALSE;
					timer.PT := setting.modeStillImaging.timeMotorWait;
					fbMotor.bMoveVelocity := FALSE; // this stops the motor
					state := STATE_MOVE_WAIT;
				END_IF;

			ELSE
				// continuous: motor keeps running, go straight into the capture loop
				state := STATE_CAPTURE;
			END_IF;

		STATE_MOVE_WAIT:
			timer.IN := TRUE;
			IF timer.Q THEN

				timer.IN := FALSE;
				state := GoToState(STATE_CAPTURE, setting.enableMotor, setting.enableCamera, STATE_MOVE, STATE_CAPTURE, STATE_DONE);
				IF state = STATE_MOVE THEN
					timer.IN := FALSE;
					timer.PT := setting.modeStillImaging.timeMotorRun;
				END_IF;
			END_IF;

		STATE_CAPTURE:
			IF fbCamera.camIsReady THEN
				fbCamera.bTriggerSave := TRUE; //Take img
				state := GoToState(STATE_CAPTURING, setting.enableMotor, setting.enableCamera, STATE_MOVE, STATE_CAPTURE, STATE_DONE);
			END_IF;

		STATE_CAPTURING:
			IF fbCamera.camIsReady THEN // when img has ben taken
				IF setting.mode = MODE_STILL_IMAGING THEN
					state := GoToState(STATE_MOVE, setting.enableMotor, setting.enableCamera, STATE_MOVE, STATE_CAPTURE, STATE_DONE);
					IF state = STATE_MOVE THEN
						timer.IN := FALSE;
						timer.PT := setting.modeStillImaging.timeMotorRun;
					END_IF;
				ELSIF setting.mode = MODE_CONTINUOUS AND setting.modeContinuous.useTimer THEN
					timer.IN := FALSE;
					timer.PT := setting.modeContinuous.timeBetweenImaging;
					state := STATE_CAPTURE_WAIT;
				ELSE
					// continuous, no timer: loop straight back into the next capture
					state := STATE_CAPTURE;
				END_IF;
			END_IF;

			IF NOT run THEN
				timer.IN := FALSE;
				state := STATE_DONE;
			END_IF;

		STATE_CAPTURE_WAIT:
			timer.IN := TRUE;
			IF timer.Q THEN
				timer.IN := FALSE;
				state := STATE_CAPTURE;
			END_IF;

			IF NOT run THEN
				timer.IN := FALSE;
				state := STATE_DONE;
			END_IF;

		STATE_DONE:
			fbMotor.bMoveVelocity := FALSE; // this stops the motor
			IF run THEN
				state := GoToState(STATE_MOVE, setting.enableMotor, setting.enableCamera, STATE_MOVE, STATE_CAPTURE, STATE_DONE);
				IF state = STATE_MOVE THEN
					timer.IN := FALSE;
					timer.PT := setting.modeStillImaging.timeMotorRun;
				END_IF;
			END_IF;
	END_CASE;

	timer();

	fbCamera( pgCamera := ADR(gCamera), bImageAcquisitionReady := gCameraImageAcquisitionReady,
		udiCameraStatus := gCameraStatus, usiAcceptedAcquisitionCnt := gCameraAcceptedAcquisitionCnt,
		usiCompletedAcquisitionCnt := gCameraCompletedAcquisitionCnt, bImageProcessingActive := gCameraImageProcessingActive,
		diImageNettime := gCameraImageNettime, usiFailedAcquisitionCnt := gCameraFailedAcquisitionCnt,
		usiReadGainLevel := gCameraReadGainLevel, udiReadExposureTime := gCameraReadExposureTime, usiLightWarningCnt := gCameraLightWarningCnt);

	gCameraImageAcquisition := fbCamera.bImageAcquisition;
	gCameraSearchAcquisitionSettings := fbCamera.bSearchAcquisitionSettings;

	fbMotor( pAxis := ADR(gAxis_1), enableMotor := setting.enableMotor, doAutotune := setting.doAutotune, Velocity := setting.maxVelocity );

	MC_BR_ReadCyclicPosition_0();
	MC_BR_ProcessParID_AcpAx_0();
	sEncoder := 	MC_BR_ReadCyclicPosition_0.CyclicPosition;
END_PROGRAM

PROGRAM _EXIT
	fbMotor(EXIT_MOTOR := TRUE);
	(* fbMotor does not currently expose a shutdown/disable command. *)
END_PROGRAM
