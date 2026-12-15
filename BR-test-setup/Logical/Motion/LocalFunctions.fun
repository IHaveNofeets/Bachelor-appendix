
{REDUND_ERROR} FUNCTION_BLOCK Camera (*TCP camera image streamer*) (*$GROUP=User,$CAT=User,$GROUPICON=User.png,$CATICON=User.png*)
	VAR_INPUT
		bTriggerSave : {REDUND_UNREPLICABLE} BOOL := FALSE;
		pgCamera : REFERENCE TO ViComponentType;
		uTcpPort : UINT := 5000;
		bImageAcquisitionReady : BOOL;
		udiCameraStatus : UDINT;
		usiAcceptedAcquisitionCnt : USINT;
		usiCompletedAcquisitionCnt : USINT;
		bImageProcessingActive : BOOL;
		diImageNettime : DINT;
		usiFailedAcquisitionCnt : USINT;
		usiReadGainLevel : USINT;
		udiReadExposureTime : UDINT;
		usiLightWarningCnt : USINT;
		initCam : BOOL := FALSE;
	END_VAR
	VAR_OUTPUT
		bImageAcquisition : BOOL;
		bSearchAcquisitionSettings : BOOL;
		bAcquisitionSettingsReady : BOOL;
		bTcpReady : BOOL;
		bClientConnected : BOOL;
		TcpStatus : UINT;
		ImageStatus : DINT;
		AcquisitionReady : BOOL;
		CameraStatus : UDINT;
		AcceptedAcquisitionCount : USINT;
		CompletedAcquisitionCount : USINT;
		ImageProcessingActive : BOOL;
		ImageNettime : DINT;
		FailedAcquisitionCount : USINT;
		AppliedGainLevel : USINT;
		AppliedExposureTime : UDINT;
		LightWarningCount : USINT;
		LastImageSize : UDINT;
		FramesSent : UDINT;
		Focus : UINT := 31591;
		camIsReady : BOOL := FALSE;
	END_VAR
	VAR
		uState : USINT := 0;
		fbGetImage1 : ViBaseGetImage;
		fbGetImage : ViAccessGetImage;
		fbTcpOpen : TcpOpen;
		fbTcpServer : TcpServer;
		fbTcpSend : TcpSend;
		fbTcpClose : TcpClose;
		bAcquisitionRequested : BOOL;
		uAcquisitionAcceptedBaseline : USINT;
		uAcquisitionCompletedBaseline : USINT;
		uAcquisitionFailedBaseline : USINT;
		diSearchImageNettimeBaseline : DINT;
		diImageNettimeBaseline : DINT;
		uConfigurationWaitCycles : USINT;
		bImageReadyToSend : BOOL;
		aImageBuffer : ARRAY[0..4194303] OF USINT;
		aLengthHeader : ARRAY[0..3] OF USINT;
		uServerIdent : UDINT := 0;
		uClientIdent : UDINT := 0;
		uSendOffset : UDINT := 0;
		uSendLength : UDINT := 0;
		uFramePart : USINT := 0;
		sClientIp : STRING[16];
		sImageName : STRING[50] := 'Image01';
		fbAccessBasis : ViAccessBasis;
		bAccessBasisReady : BOOL := FALSE;
	END_VAR
END_FUNCTION_BLOCK

{REDUND_ERROR} FUNCTION_BLOCK Motor (*Encapsulates axis enable/power/home/autotune/move sequencing*) (*$GROUP=User,$CAT=User,$GROUPICON=User.png,$CATICON=User.png*)
	VAR_INPUT
		pAxis : UDINT;
		initMotor : BOOL := FALSE;
		enableMotor : BOOL := FALSE;
		doAutotune : BOOL := FALSE;
		bMoveVelocity : BOOL := FALSE;
		Velocity : REAL := 10.0;
		Acceleration : REAL := 50.0;
		Deceleration : REAL := 50.0;
		AutoTuneMode : MpAxisAutoTuneModeEnum := mcAXIS_TUNE_AUTOMATIC;
		AutoTuneOrientation : McAcpAxAutoTuneOrientationEnum := mcACPAX_ORIENTATION_HORIZONTAL;
		AutoTuneMaxCurrentPercent : REAL := 50.0;
		AutoTuneMaxDistance : LREAL := 10.0;
		AutoTuneMaxPositionError : LREAL := 5.0;
		AutoTuneSaveControllerSettings : BOOL := FALSE;
		EXIT_MOTOR : BOOL := FALSE;
	END_VAR
	VAR_OUTPUT
		motorIsReady : BOOL := FALSE;
		bIsHomed : BOOL;
		bActive : BOOL;
		bAutoTuneDone : BOOL;
		bError : BOOL;
		StatusID : DINT;
	END_VAR
	VAR
		uState : USINT := 0;
		fbAxis : MpAxisBasic;
		Parameters : MpAxisBasicParType;
	END_VAR
END_FUNCTION_BLOCK

{REDUND_ERROR} FUNCTION GoToState : MAIN_STATES (* *) (*$GROUP=User,$CAT=User,$GROUPICON=User.png,$CATICON=User.png*)
	VAR_INPUT
		newState : MAIN_STATES;
		canDoState1 : BOOL;
		canDoState2 : BOOL;
		state1 : MAIN_STATES;
		state2 : MAIN_STATES;
		fallBackState : MAIN_STATES;
	END_VAR
END_FUNCTION
