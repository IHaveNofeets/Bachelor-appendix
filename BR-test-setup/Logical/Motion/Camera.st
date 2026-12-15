(* TCP image streamer: the PLC listens for a PC client and sends length-framed JPEG data. *)
FUNCTION_BLOCK Camera
	bImageAcquisition := FALSE;
	bSearchAcquisitionSettings := FALSE;
	AcquisitionReady := bImageAcquisitionReady;
	CameraStatus := udiCameraStatus;
	AcceptedAcquisitionCount := usiAcceptedAcquisitionCnt;
	CompletedAcquisitionCount := usiCompletedAcquisitionCnt;
	ImageProcessingActive := bImageProcessingActive;
	ImageNettime := diImageNettime;
	FailedAcquisitionCount := usiFailedAcquisitionCnt;
	AppliedGainLevel := usiReadGainLevel;
	AppliedExposureTime := udiReadExposureTime;
	LightWarningCount := usiLightWarningCnt;
	
	IF bImageAcquisitionReady THEN
		bAccessBasisReady := TRUE; // latched: bImageAcquisitionReady drops again once busy/processing
	END_IF;

	fbAccessBasis.MpLink := ADR(pgCamera);
	fbAccessBasis.Enable := bAccessBasisReady;
	fbAccessBasis.KeepImage := TRUE;
	fbAccessBasis();


	CASE uState OF
		0: // preinit
			IF initCam THEN
				uState := 1;
			END_IF;
			
		1: (* Open a listening socket on all controller interfaces *)
			bAcquisitionSettingsReady := FALSE;
			bTcpReady := FALSE;
			bClientConnected := FALSE;
			fbTcpOpen.enable := TRUE;
			fbTcpOpen.pIfAddr := 0;
			fbTcpOpen.port := uTcpPort;
			fbTcpOpen.options := tcpOPT_REUSEADDR;
			fbTcpOpen();
			TcpStatus := fbTcpOpen.status;

			IF fbTcpOpen.status = ERR_OK THEN
				uServerIdent := fbTcpOpen.ident;
				fbTcpOpen.enable := FALSE;
				bTcpReady := TRUE;
				uState := 10;
			ELSIF fbTcpOpen.status <> ERR_FUB_BUSY THEN
				fbTcpOpen.enable := FALSE;
				uState := 1;
			END_IF;

		10: (* Wait for the Python receiver to connect *)
			bTcpReady := TRUE;
			fbTcpServer.enable := TRUE;
			fbTcpServer.ident := uServerIdent;
			fbTcpServer.backlog := 1;
			fbTcpServer.pIpAddr := ADR(sClientIp);
			fbTcpServer();
			TcpStatus := fbTcpServer.status;

			IF fbTcpServer.status = ERR_OK THEN
				uClientIdent := fbTcpServer.identclnt;
				fbTcpServer.enable := FALSE;
				bClientConnected := TRUE;
				uConfigurationWaitCycles := 0;
				//uState := 12;
				//focus = 31591
				uState := 20;
			ELSIF fbTcpServer.status <> ERR_FUB_BUSY THEN
				fbTcpServer.enable := FALSE;
				uState := 91;
			END_IF;

		12: (* Enable the documented automatic focus and exposure search *)
			bTcpReady := TRUE;
			bClientConnected := TRUE;
			bAcquisitionSettingsReady := FALSE;
			// bSearchAcquisitionSettings := TRUE;
			IF uConfigurationWaitCycles < 2 THEN
				uConfigurationWaitCycles := uConfigurationWaitCycles + 1;
			ELSIF bImageAcquisitionReady THEN
				uAcquisitionAcceptedBaseline := usiAcceptedAcquisitionCnt;
				uAcquisitionCompletedBaseline := usiCompletedAcquisitionCnt;
				uAcquisitionFailedBaseline := usiFailedAcquisitionCnt;
				diSearchImageNettimeBaseline := diImageNettime;
				bImageAcquisition := TRUE;
				uState := 13;
			END_IF;

		13: (* Hold the calibration trigger until the camera accepts it *)
			// bSearchAcquisitionSettings := TRUE;
			IF usiFailedAcquisitionCnt <> uAcquisitionFailedBaseline THEN
				uConfigurationWaitCycles := 0;
				uState := 12;
			ELSIF usiAcceptedAcquisitionCnt <> uAcquisitionAcceptedBaseline THEN
				uState := 14;
			ELSE
				bImageAcquisition := TRUE;
			END_IF;

		14: (* Wait for calibration and image processing to finish *)
			// bSearchAcquisitionSettings := TRUE;
			IF usiFailedAcquisitionCnt <> uAcquisitionFailedBaseline THEN
				uConfigurationWaitCycles := 0;
				uState := 12;
			ELSIF usiCompletedAcquisitionCnt <> uAcquisitionCompletedBaseline THEN
				uState := 15;
			END_IF;

		15: (* Readback confirms that the camera applied a valid exposure *)
			// bSearchAcquisitionSettings := TRUE;
			IF (udiReadExposureTime > 0) AND bImageAcquisitionReady AND NOT bImageProcessingActive AND (diImageNettime <> diSearchImageNettimeBaseline) THEN
				bAcquisitionSettingsReady := TRUE;
				uState := 20;
			END_IF;

		20: (* Wait for a trigger after the PC is connected and calibrated *)
			camIsReady := TRUE;
			bTcpReady := TRUE;
			bClientConnected := TRUE;
			// bSearchAcquisitionSettings := TRUE;
			IF bTriggerSave THEN
				bTriggerSave := FALSE;
				bAcquisitionRequested := TRUE;
			END_IF;
			IF bAcquisitionRequested THEN
				camIsReady := FALSE;
			END_IF;
			
			IF bAcquisitionRequested AND bImageAcquisitionReady THEN
				bAcquisitionRequested := FALSE;
				uAcquisitionAcceptedBaseline := usiAcceptedAcquisitionCnt;
				uAcquisitionCompletedBaseline := usiCompletedAcquisitionCnt;
				uAcquisitionFailedBaseline := usiFailedAcquisitionCnt;
				diImageNettimeBaseline := diImageNettime;
				bImageAcquisition := TRUE;
				uState := 25;
			END_IF;

		25: (* Hold the trigger until the camera accepts it *)
			// bSearchAcquisitionSettings := TRUE;
			IF usiFailedAcquisitionCnt <> uAcquisitionFailedBaseline THEN
				uState := 20;
			ELSIF usiAcceptedAcquisitionCnt <> uAcquisitionAcceptedBaseline THEN
				uState := 26;
			ELSE
				bImageAcquisition := TRUE;
			END_IF;

		26: (* Wait for the fresh camera frame before retrieving it *)
			// bSearchAcquisitionSettings := TRUE;
			IF usiCompletedAcquisitionCnt <> uAcquisitionCompletedBaseline THEN
				uState := 27;
			ELSIF usiFailedAcquisitionCnt <> uAcquisitionFailedBaseline THEN
				uState := 20;
			END_IF;

		27: (* Wait until the vision application has published the new frame *)
			// bSearchAcquisitionSettings := TRUE;
			IF usiFailedAcquisitionCnt <> uAcquisitionFailedBaseline THEN
				uState := 20;
			ELSIF (diImageNettime <> diImageNettimeBaseline) AND NOT bImageProcessingActive THEN
				fbGetImage.MpLink := ADR(pgCamera);
				fbGetImage.Type := viACCESS_IMAGE_TYPE_JPG;//viBASE_IMAGE_TYPE_JPG;
				fbGetImage.QualityLevel := 75;
				//fbGetImage.Timeout := T#10s;
				fbGetImage.Buffer := ADR(aImageBuffer);
				fbGetImage.BufferSize := SIZEOF(aImageBuffer);
				fbGetImage.Execute := TRUE;
				fbGetImage.ColorImage := TRUE;
				fbGetImage.ImageName := ADR(sImageName);
				uState := 30;
			END_IF;

		30: (* Retrieve the newly acquired image into controller DRAM *)
			// bSearchAcquisitionSettings := TRUE;
			
			fbGetImage();
			ImageStatus := fbGetImage.StatusID;

			IF fbGetImage.Done THEN
				fbGetImage.Execute := FALSE;
				bImageReadyToSend := TRUE;
				LastImageSize := fbGetImage.BufferLen;
				aLengthHeader[0] := UDINT_TO_USINT(fbGetImage.BufferLen);
				aLengthHeader[1] := UDINT_TO_USINT(SHR(fbGetImage.BufferLen, 8));
				aLengthHeader[2] := UDINT_TO_USINT(SHR(fbGetImage.BufferLen, 16));
				aLengthHeader[3] := UDINT_TO_USINT(SHR(fbGetImage.BufferLen, 24));
				uFramePart := 0;
				uSendOffset := 0;
				uSendLength := SIZEOF(aLengthHeader);
				uState := 31;
			ELSIF fbGetImage.Error THEN
				fbGetImage.Execute := FALSE;
				bImageReadyToSend := FALSE;
				uState := 32;
			END_IF;

		31:
			// bSearchAcquisitionSettings := TRUE;
			fbGetImage();
			ImageStatus := fbGetImage.StatusID;
			IF bImageReadyToSend THEN
				uState := 40;
			ELSE
				uState := 20;
			END_IF;
		32:
			uState := 32;
		40: (* Send the length header and then the JPEG without copying it *)
			// bSearchAcquisitionSettings := TRUE;
			fbTcpSend.enable := TRUE;
			fbTcpSend.ident := uClientIdent;
			IF uFramePart = 0 THEN
				fbTcpSend.pData := ADR(aLengthHeader) + uSendOffset;
			ELSE
				fbTcpSend.pData := ADR(aImageBuffer) + uSendOffset;
			END_IF;
			fbTcpSend.datalen := uSendLength - uSendOffset;
			fbTcpSend.flags := 0;
			fbTcpSend();
			TcpStatus := fbTcpSend.status;

			IF fbTcpSend.status = ERR_OK THEN
				fbTcpSend.enable := FALSE;
				IF uFramePart = 0 THEN
					uFramePart := 1;
					uSendOffset := 0;
					uSendLength := LastImageSize;
				ELSE
					FramesSent := FramesSent + 1;
					uState := 20;
				END_IF;
			ELSIF fbTcpSend.status = tcpERR_SENTLEN THEN
				uSendOffset := uSendOffset + fbTcpSend.sentlen;
				fbTcpSend.enable := FALSE;
			ELSIF fbTcpSend.status = tcpERR_WOULDBLOCK THEN
				fbTcpSend.enable := FALSE;
			ELSIF fbTcpSend.status <> ERR_FUB_BUSY THEN
				fbTcpSend.enable := FALSE;
				uState := 90;
			END_IF;

		90: (* Close a disconnected client and wait for another connection *)
			fbTcpClose.enable := TRUE;
			fbTcpClose.ident := uClientIdent;
			fbTcpClose.how := tcpSHUT_RD OR tcpSHUT_WR;
			fbTcpClose();
			TcpStatus := fbTcpClose.status;
			IF fbTcpClose.status <> ERR_FUB_BUSY THEN
				fbTcpClose.enable := FALSE;
				uClientIdent := 0;
				bClientConnected := FALSE;
				uState := 10;
			END_IF;

		91: (* Reopen the listening socket after a server error *)
			fbTcpClose.enable := TRUE;
			fbTcpClose.ident := uServerIdent;
			fbTcpClose.how := tcpSHUT_RD OR tcpSHUT_WR;
			fbTcpClose();
			TcpStatus := fbTcpClose.status;
			IF fbTcpClose.status <> ERR_FUB_BUSY THEN
				fbTcpClose.enable := FALSE;
				uServerIdent := 0;
				bTcpReady := FALSE;
				uState := 0;
			END_IF;
	END_CASE;

END_FUNCTION_BLOCK
